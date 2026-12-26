"""验证原尺寸采集归档、三轮查询、Occ/GS 监督及 ICNR 初始化。

模块: tests/test_vision.py
依赖: unittest, torch, numpy, ByteDrive-JEPAGenie
读取配置: config/default.yaml
对外接口: unittest 测试发现
"""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copyfile
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from robotic_vision.archives import ArchiveDataset, REQUIRED_CAMERAS, discover, rebind_entries, split_entries
from robotic_vision.attention import CalibratedAttention, project_centers
from robotic_vision.batches import ArchiveLoader, collate_frames
from robotic_vision.collector import bind_collector
from robotic_vision.config import ROOT, load_config
from robotic_vision.feature_cache import DinoCache
from robotic_vision.model import FrozenDino, VisionModel, VolumeModel
from robotic_vision.rendering import _render_group, require_batched_renderer
from robotic_vision.training import (METRICS_VERSION, VERSION, _epoch, _fingerprint, _MetricSums, _rgb_augmentation,
                                     _occupancy_counts, _occupancy_rates, _reconstruction_group, _recover_weights,
                                     _summarize, _train, _validation_entries, reconstruction, validate)


class FixtureDino(nn.Module):
    """保留 RGB 与二维采样关系的小型合成特征面。"""

    def forward(self, rgb):
        gray = rgb.mean(dim=2, keepdim=True)
        return F.avg_pool2d(gray.flatten(0, 1), 16, stride=16).unflatten(0, rgb.shape[:2]).expand(-1, -1, 384, -1, -1)


def write_archive(path, *, seed, missing_seg=False, size=(32, 24), frames=1, sizes=None, textured=False):
    collector = bind_collector(load_config()["collector_root"])
    options = collector.load("config").load_config()["storage"]["numeric_export"]
    ArrayArchiveWriter = collector.load("data").ArrayArchiveWriter
    info = {"task": {"workspace": [[-0.4, -0.4, 0], [0.4, 0.4, 0.4]]}, "entities": {}}
    attrs = {"pipeline": "world3d", "task": "cloth", "bundle_id": str(seed).zfill(64), "seed": seed}
    arrays = {"point_cloud/xyz": np.array([[0, 0, 0.05], [0.08, 0, 0.05]], dtype=np.float32),
              "point_cloud/color": np.full((2, 3), 100, dtype=np.uint8)}
    calibration = {}
    for index, camera in enumerate((*REQUIRED_CAMERAS, "extra", "preview")):
        width, height = (sizes or {}).get(camera, size)
        K = [[28, 0, (width - 1) / 2], [0, 28, (height - 1) / 2], [0, 0, 1]]
        calibration[camera] = {"width": width, "height": height, "K": K,
                               "camera_to_world_R": np.eye(3).tolist(),
                               "camera_to_world_t": [index * 0.01, 0, 1.2], "near": 0.01, "far": 2.0}
        arrays[f"{camera}/rgb"] = np.full((height, width, 3), 40 + index * 24, dtype=np.uint8)
        if textured:
            ys, xs = np.indices((height, width))
            arrays[f"{camera}/rgb"] += ((xs + 2 * ys) % 31).astype(np.uint8)[..., None]
        if camera == "preview":
            continue
        arrays[f"{camera}/depth"] = np.full((height, width), 1.15, dtype=np.float32)
        arrays[f"{camera}/depth_valid"] = np.ones((height, width), dtype=bool)
        if not (missing_seg and camera == "front_left"):
            arrays[f"{camera}/seg_class"] = np.full((height, width), 4, dtype=np.int32)
    with ArrayArchiveWriter(path, options, info, attrs) as archive:
        for frame in range(frames):
            archive.write(frame, arrays, {}, {"calibration": calibration})


class VisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.settings = load_config()
        cls.collector = bind_collector(cls.settings["collector_root"])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_collector_imports_are_isolated(self):
        script = dedent("""
            from importlib.util import find_spec
            from pathlib import Path
            import sys
            from types import ModuleType

            import config
            assert Path(config.__file__).resolve() == Path.cwd() / "config" / "__init__.py"
            from robotic_vision.collector import bind_collector
            from robotic_vision.config import load_config

            host_modules = {"config": config, "data": ModuleType("data"), "src": ModuleType("src")}
            sys.modules.update(host_modules)
            search_path = list(sys.path)
            root = Path(load_config()["collector_root"])
            collector = bind_collector(root)
            assert bind_collector(root / ".") is collector
            upstream = collector.load("data.array_archive")
            assert upstream.project_path(".") == root
            assert collector.load("data").ArrayArchiveReader is upstream.ArrayArchiveReader
            assert collector.load("src.model.world3d.encoder_decoder.losses").reconstruction_terms
            assert collector.load("src.training.checkpoints").EMA
            assert collector.load("src.training.optimizer").adamw_param_groups
            assert sys.path == search_path
            assert all(sys.modules[name] is module for name, module in host_modules.items())
            assert find_spec("robotic_vision.tests") is None
            assert find_spec("robotic_vision.robotic_vision") is None
            """)
        result = run([sys.executable, "-B", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_config_overrides_and_external_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "checkpoints"
            self.assertFalse(output.is_relative_to(ROOT))
            override = root / "override.yaml"
            for empty in ("", "  # empty\n", "null\n"):
                override.write_text(empty, encoding="utf-8")
                self.assertEqual(load_config(override), self.settings)
            override.write_text("[1, 2]\n", encoding="utf-8")
            with self.assertRaises(ValueError) as error:
                load_config(override)
            self.assertIn(str(override), str(error.exception))
            override.write_text(
                f"output: '{output.as_posix()}'\n"
                "supervision:\n"
                "  gaussians_per_voxel: 8\n"
                "  sh_degree: 1\n"
                "  semantic_classes: 4\n"
                "  loss_curriculum:\n"
                "    start_scales: {coverage: 0.25, opacity_bounds: 0.5}\n",
                encoding="utf-8",
            )
            settings = load_config(override)
            self.assertEqual(settings["output"], str(output))
            self.assertEqual(load_config(output=output)["output"], str(output))
            supervision = settings["supervision"]
            self.assertTrue({"gaussians_per_voxel", "sh_degree", "semantic_classes"}.isdisjoint(supervision))
            losses = self.collector.load("src.model.world3d.encoder_decoder.losses")
            weights = losses.scheduled_loss_weights(supervision, 0, 100)
            self.assertEqual(weights["coverage"], 0.25 * supervision["loss_weights"]["coverage"])
            self.assertEqual(weights["opacity_bounds"], 0.5 * supervision["loss_weights"]["opacity_bounds"])
            for value, field in (
                ("sh_degree: 2", "supervision.sh_degree"),
                ("loss_curriculum: {start_scales: {unknown: 0.5}}", "start_scales.unknown"),
                ("loss_curriculum: {start_scales: {opacity_bounds: -1}}", "start_scales.opacity_bounds"),
            ):
                override.write_text(f"supervision: {{{value}}}\n", encoding="utf-8")
                with self.assertRaises(ValueError) as error:
                    load_config(override)
                self.assertIn(field, str(error.exception))

    def test_dino_fingerprint_uses_existing_digest_format(self):
        legacy_digest = self.collector.load("data.meanflow.learning").file_digest
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / name for name in ("config.json", "model-01.safetensors", "model-02.safetensors")]
            for path in paths:
                path.write_bytes(path.name.encode("ascii"))
            self.assertEqual(_fingerprint({"dino_weights": root}), {path.name: legacy_digest(path) for path in paths})
            resident = {"dino_weights": root, "model": {"dino_weight_dtype": "bf16"}}
            self.assertEqual(_fingerprint(resident), {**_fingerprint({"dino_weights": root}), "weight_dtype": "bf16"})

    def test_default_topology_and_icnr(self):
        pixel_shuffle_3d = self.collector.load("src.model.world3d.encoder_decoder.model").pixel_shuffle_3d

        cfg = self.settings
        self.assertEqual(cfg["model"]["channels"], [128, 192, 256])
        network = VolumeModel(cfg["model"], cfg["supervision"], cfg["collector_root"])
        self.assertEqual(network.query.shape, (6912, 192))
        self.assertEqual([len(block) for block in network.refine_queries], [3, 3, 3])
        self.assertEqual(len(network.level3), 6)
        for conv in network.up:
            channels = conv.out_channels // 8
            block = conv.weight.reshape(channels, 8, conv.in_channels, 1, 1, 1)
            tensor = torch.randn(1, conv.in_channels, 2, 3, 1)
            expected = F.interpolate(F.conv3d(tensor, block[:, 0]), scale_factor=2, mode="nearest")
            actual = pixel_shuffle_3d(conv(tensor), channels)
            torch.testing.assert_close(actual, expected)
            actual[..., ::2, ::2, ::2].sum().backward()
            grad = conv.weight.grad.reshape_as(block)
            self.assertGreater(grad[:, 0].abs().sum().item(), 0)
            self.assertEqual(grad[:, 1:].abs().sum().item(), 0)
        aux = pixel_shuffle_3d(torch.arange(8).reshape(1, 8, 1, 1, 1), 1)
        torch.testing.assert_close(aux, torch.arange(8).reshape(1, 1, 2, 2, 2))

    def test_projection_and_empty_attention(self):
        grid = torch.tensor([[0.5, 0.5, 0.5]])
        K = torch.tensor([[[[16., 0., 8.], [0., 16., 8.], [0., 0., 1.]]]]).expand(-1, 3, -1, -1)
        view = torch.eye(4).view(1, 1, 4, 4).repeat(1, 3, 1, 1)
        view[0, 1, 0, 3] = 0.5
        view[0, 2, 2, 3] = -2
        near_far = torch.tensor([[[0.01, 3.0]]]).expand(-1, 3, -1)
        bounds = torch.tensor([[[-0.5, -0.5, 0.5], [0.5, 0.5, 1.5]]])
        coords, valid, geometry = project_centers(grid, K, view, near_far, bounds)
        torch.testing.assert_close(coords[0, :2, 0], torch.tensor([[8., 8.], [16., 8.]]))
        self.assertEqual(valid.flatten().tolist(), [True, True, False])
        query = (50 + 10 * torch.randn(1, 1, 8)).to(torch.bfloat16).requires_grad_()
        attention = CalibratedAttention(8, self.settings["model"]["offset_fractions"])
        features = torch.randn(1, 3, 8, 2, 2)
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            patch.object(attention.offsets, "forward", wraps=attention.offsets.forward) as offset,
            patch.object(attention.scores, "forward", wraps=attention.scores.forward) as score,
        ):
            result = attention(query, features, coords, valid & False, geometry, ((24, 32),) * 3)
        projected = offset.call_args.args[0]
        self.assertIs(projected, score.call_args.args[0])
        torch.testing.assert_close(projected, F.layer_norm(query.float(), (8,)).to(query.dtype))
        torch.testing.assert_close(result, query, rtol=0, atol=0)
        result.sum().backward()
        torch.testing.assert_close(query.grad, torch.ones_like(query))

    def test_sampling_grid_scales_with_native_resolution(self):
        attention = CalibratedAttention(8, self.settings["model"]["offset_fractions"])
        query = torch.zeros(1, 1, 8)
        geometry = torch.zeros(1, 3, 1, 13)
        depth_valid = torch.ones(1, 3, 1, dtype=torch.bool)
        grids = []
        with patch("robotic_vision.attention.F.grid_sample", wraps=F.grid_sample) as sample:
            for scale in (1, 2):
                pixels = torch.tensor([[[[30., 22.]]]]).expand(1, 3, 1, 2) * scale
                field = torch.randn(1, 3, 8, 3 * scale, 4 * scale)
                attention(query, field, pixels, depth_valid, geometry, ((48 * scale, 64 * scale),) * 3)
                extent = torch.tensor([field.shape[-1], field.shape[-2]])
                grids.append(((sample.call_args.args[1] + 1) * extent * 0.5) * 16)
            native_edge = torch.tensor([[[[49., 33.]]]]).expand(1, 3, 1, 2)
            with torch.no_grad():
                attention.offsets.bias.zero_()
            result = attention(query, torch.ones(1, 3, 8, 2, 3), native_edge, depth_valid, geometry, ((33, 49),) * 3)
            torch.testing.assert_close(result, query, atol=0, rtol=0)
        torch.testing.assert_close(grids[0] * 2, grids[1])

    def test_sampling_uses_patch_centers_and_per_view_bounds(self):
        attention = CalibratedAttention(8, self.settings["model"]["offset_fractions"])
        query = torch.zeros(1, 1, 8)
        features = (((0, 1), torch.zeros(1, 2, 8, 30, 53)), ((2,), torch.zeros(1, 1, 8, 30, 32)))
        pixels = torch.tensor([[[[400., 240.]], [[400., 240.]], [[512., 240.]]]])
        valid = torch.ones(1, 3, 1, dtype=torch.bool)
        geometry = torch.zeros(1, 3, 1, 13)
        with patch("robotic_vision.attention.F.grid_sample", wraps=F.grid_sample) as sample:
            attention(query, features, pixels, valid, geometry, ((480, 848), (480, 848), (480, 512)))
        wrist_grid = sample.call_args_list[0].args[1].reshape(1, 2, 4, 1, 4, 2)
        xy = ((wrist_grid + 1) * torch.tensor([53, 30]) / 2) * 16
        torch.testing.assert_close(xy[0, 0, 0, 0], torch.tensor([[392., 240.], [408., 240.],
                                                               [400., 232.], [400., 248.]]))
        top_grid = sample.call_args_list[1].args[1].reshape(1, 4, 1, 4, 2)
        top_xy = ((top_grid + 1) * torch.tensor([32, 30]) / 2) * 16
        self.assertAlmostEqual(top_xy[0, 0, 0, 0, 0].item(), 512 - 8.768434, places=3)
        self.assertTrue((top_grid[0, 0, 0, 1:] == -2).all())
        with torch.no_grad():
            attention.offsets.bias.zero_()
        pixels.fill_(1.0)
        with patch("robotic_vision.attention.F.grid_sample", wraps=F.grid_sample) as sample:
            attention(query, features, pixels, valid, geometry, ((480, 848), (480, 848), (480, 512)))
        first_center = ((sample.call_args_list[1].args[1] + 1) * torch.tensor([32, 30]) / 2) * 16
        torch.testing.assert_close(first_center, torch.full_like(first_center, 8.0))
        pixels[0, 2, 0] = torch.tensor([510.0, 478.0])
        with patch("robotic_vision.attention.F.grid_sample", wraps=F.grid_sample) as sample:
            attention(query, features, pixels, valid, geometry, ((480, 848), (480, 848), (480, 512)))
        last_center = ((sample.call_args_list[1].args[1] + 1) * torch.tensor([32, 30]) / 2) * 16
        torch.testing.assert_close(last_center, torch.tensor([504.0, 472.0]).expand_as(last_center))

    def test_frozen_dino_extracts_single_pass_stride_sixteen_patches(self):
        class PatchBackbone(nn.Module):
            config = SimpleNamespace(patch_size=16, hidden_size=384, num_register_tokens=4, use_gated_mlp=True)

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))
                self.calls = 0

            def forward(self, pixel_values):
                self.calls += 1
                patches = F.avg_pool2d(pixel_values[:, :1], 16).flatten(2).transpose(1, 2)
                markers = patches.new_zeros(patches.shape[0], 5, 1)
                return SimpleNamespace(last_hidden_state=torch.cat((markers, patches), dim=1).expand(-1, -1, 384))

        backbone = PatchBackbone()
        with patch("transformers.DINOv3ViTModel.from_pretrained", return_value=backbone):
            model = FrozenDino(self.settings["dino_weights"])
        rgb = torch.rand(1, 2, 3, 33, 49)
        normalized = (rgb.flatten(0, 1) - model.mean) / model.std
        expected = F.avg_pool2d(normalized[:, :1], 16, stride=16).unflatten(0, (1, 2))
        features = model(rgb)
        self.assertEqual(backbone.calls, 1)
        self.assertEqual(features.shape, (1, 2, 384, 2, 3))
        torch.testing.assert_close(features[:, :, :1], expected)
        with self.assertRaises(ValueError):
            model(torch.rand(1, 2, 3, 15, 32))

    def test_joint_attention_bias_and_wrist_mask(self):
        attention = CalibratedAttention(8, self.settings["model"]["offset_fractions"])
        with torch.no_grad():
            attention.offsets.bias.zero_()
            attention.bias_query.weight.zero_()
            attention.bias_query.bias.zero_()
            attention.bias_geometry.weight.zero_()
            attention.bias_geometry.bias.zero_()
            attention.bias_geometry.weight[0, -1] = 2
            attention.bias_key.weight.zero_()
            attention.bias_key.weight[0, 0] = 1
            nn.init.eye_(attention.output.weight)
        query = torch.zeros(1, 1, 8)
        pixels = torch.full((1, 3, 1, 2), 8.)
        depth_valid = torch.ones(1, 3, 1, dtype=torch.bool)
        field = torch.zeros(1, 3, 8, 2, 2)
        field[0, 0, 0] = 1
        geometry = torch.zeros(1, 3, 1, 13)
        baseline = attention(query, field, pixels, depth_valid, geometry, ((16, 16),) * 3)
        geometry[0, 0, 0, -1] = 1
        preferred = attention(query, field, pixels, depth_valid, geometry, ((16, 16),) * 3)
        self.assertGreater(preferred[0, 0, 0].item(), baseline[0, 0, 0].item())
        swapped = attention(query, field.flip(1), pixels, depth_valid, geometry, ((16, 16),) * 3)
        torch.testing.assert_close(swapped, baseline)
        active = torch.tensor([[False, True, True]])
        masked = attention(query, field, pixels, depth_valid, geometry, ((16, 16),) * 3, active)
        torch.testing.assert_close(masked, query, atol=0, rtol=0)
        grouped = (((0, 2), field[:, [0, 2]]), ((1,), field[:, 1:2]))
        torch.testing.assert_close(attention(query, grouped, pixels, depth_valid, geometry, ((16, 16),) * 3), preferred)

    def test_augmentation_gain_and_single_wrist_dropout(self):
        rgb = torch.full((12, 3, 3, 2, 2), 0.5)
        brightness, gain, active = _rgb_augmentation(12, 3, rgb.device, {"brightness": 0.2, "color_gain": 0., "wrist_dropout": 1.})
        common = rgb * brightness * gain
        torch.testing.assert_close(common, common[:, :1, :1].expand_as(common))
        self.assertTrue(active[:, 2].all())
        self.assertTrue((active.sum(dim=1) == 2).all())
        self.assertTrue(((common >= 0.4) & (common <= 0.6)).all())
        brightness, gain, active = _rgb_augmentation(12, 3, rgb.device, {"brightness": 0., "color_gain": 0.05, "wrist_dropout": 0.})
        color = rgb * brightness * gain
        self.assertTrue(active.all())
        self.assertGreater(color[0, :, :, 0, 0].std().item(), 0)
        self.assertTrue(((color >= 0.475) & (color <= 0.525)).all())
        torch.testing.assert_close(rgb, torch.full_like(rgb, 0.5))

    def test_bfloat16_latent_and_decoder_normalization(self):
        pixel_shuffle_3d = self.collector.load("src.model.world3d.encoder_decoder.model").pixel_shuffle_3d

        settings = deepcopy(self.settings)
        settings["model"].update(level1_size=[8, 8, 4], channels=[8, 12, 16])
        with patch("robotic_vision.model.FrozenDino", return_value=FixtureDino()):
            model = VisionModel(settings)
        volume = model.volume
        levels = torch.tensor([0., 1e-6, 1., 20.]).view(1, 1, 2, 2, 1)
        channels = torch.linspace(-2, 2, 16).view(1, 16, 1, 1, 1)
        raw = (levels * channels).to(torch.bfloat16).requires_grad_()
        rgb = (torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32), torch.rand(1, 3, 24, 16))
        K = torch.tensor([[[[32., 0., 16.], [0., 32., 16.], [0., 0., 1.]]]]).expand(-1, 3, -1, -1)
        view = torch.eye(4).view(1, 1, 4, 4).expand(-1, 3, -1, -1)
        near_far = torch.tensor([[[0.01, 3.0]]]).expand(-1, 3, -1)
        bounds = torch.tensor([[[-0.5, -0.5, 0.5], [0.5, 0.5, 1.5]]])
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            patch.object(volume.level3, "forward", return_value=raw),
            patch.object(volume, "decode", wraps=volume.decode) as decode,
            patch.object(volume.refine[0], "forward", wraps=volume.refine[0].forward) as refine0,
            patch.object(volume.refine[1], "forward", wraps=volume.refine[1].forward) as refine1,
            patch.object(volume.occupancy[1], "forward", wraps=volume.occupancy[1].forward) as head1,
            patch.object(volume.occupancy[2], "forward", wraps=volume.occupancy[2].forward) as head2,
        ):
            exported = model.encode(rgb, K, view, near_far, bounds)
            decoded = model(rgb, K, view, near_far, bounds)
            features = exported
            for up, refine, head in zip(volume.up, (refine0, refine1), (head1, head2), strict=True):
                expected = F.gelu(pixel_shuffle_3d(up(features), up.out_channels // 8))
                torch.testing.assert_close(refine.call_args.args[0], expected)
                features = head.call_args.args[0]
                torch.testing.assert_close(features.float().mean(dim=1),
                                           torch.zeros_like(features[:, 0], dtype=torch.float32), atol=0.004, rtol=0)
        expected = raw.float() * (raw.float().square().mean(1, keepdim=True) + 1e-5).rsqrt()
        torch.testing.assert_close(exported, expected)
        torch.testing.assert_close(decode.call_args.args[0], exported)
        self.assertEqual(exported.dtype, torch.float32)
        loss = exported.sum() + sum(logit.float().square().mean() for logit in decoded.occupancy)
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all().item())
        for norm in volume.decoder_norm:
            self.assertTrue(torch.isfinite(norm.weight.grad).all().item())

    def test_explicit_inference_dtype_preserves_geometry(self):
        class PatchBackbone(nn.Module):
            config = SimpleNamespace(patch_size=16, hidden_size=384, num_register_tokens=4, use_gated_mlp=True)

            def __init__(self):
                super().__init__()
                self.patch = nn.Linear(3, 384)

            def forward(self, pixel_values):
                patches = F.avg_pool2d(pixel_values, 16).flatten(2).transpose(1, 2)
                tokens = self.patch(patches)
                markers = tokens.new_zeros(tokens.shape[0], 5, tokens.shape[-1])
                return SimpleNamespace(last_hidden_state=torch.cat((markers, tokens), dim=1))

        settings = deepcopy(self.settings)
        settings["model"].update(level1_size=[12, 12, 12], channels=[8, 12, 16])
        with patch("transformers.DINOv3ViTModel.from_pretrained", return_value=PatchBackbone()):
            model = VisionModel(settings).eval()
        with torch.no_grad():
            model.volume.splats[-1].bias.reshape(8, -1)[:, :3].zero_()
        names = ("volume.centers1", "volume.centers2", "dino.mean", "dino.std")
        original = {name: model.get_buffer(name).clone() for name in names}
        self.assertTrue(set(names).isdisjoint(model.state_dict()))
        rgb = tuple(torch.rand(1, 3, 33, width) for width in (49, 49, 40))
        K = torch.tensor([[[[30., 0., 24.5], [0., 30., 16.5], [0., 0., 1.]]]]).expand(-1, 3, -1, -1)
        view = torch.eye(4).view(1, 1, 4, 4).expand(-1, 3, -1, -1)
        near_far = torch.tensor([[[0.01, 3.0]]]).expand(-1, 3, -1)
        bounds = torch.tensor([[[-0.5, -0.5, 0.5], [0.5, 0.5, 1.5]]])
        args = (rgb, K, view, near_far, bounds)
        base_projection = project_centers(original["volume.centers2"], *args[1:])
        anchor = torch.lerp(bounds[0, 0], bounds[0, 1], original["volume.centers1"][0])
        for dtype, convert in ((torch.bfloat16, model.bfloat16), (torch.float16, model.half), (torch.float32, model.float)):
            with self.subTest(dtype=dtype), torch.no_grad():
                convert()
                for name in names:
                    buffer = model.get_buffer(name)
                    self.assertEqual(buffer.dtype, torch.float32)
                    torch.testing.assert_close(buffer, original[name], rtol=0, atol=0)
                projection = project_centers(model.volume.centers2, *args[1:])
                torch.testing.assert_close(projection, base_projection, rtol=0, atol=0)
                occupancy = torch.full((1, 1, *model.volume.sizes[0]), -1., dtype=dtype)
                occupancy[0, 0, 0, 0, 0] = 1.
                with patch.object(model.volume.occupancy[-1], "forward", return_value=occupancy):
                    latent = model.encode(*args)
                    decoded = model(*args)
                self.assertEqual(latent.dtype, torch.float32)
                self.assertTrue(torch.isfinite(latent).all())
                gaussians = decoded.gaussians[0]
                torch.testing.assert_close(gaussians.center, anchor.expand(1, 8, 3), rtol=0, atol=0)
                for field in (gaussians.center, gaussians.scale, gaussians.rotation, gaussians.opacity,
                              gaussians.color, gaussians.semantic, gaussians.opacity_logits):
                    self.assertEqual(field.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(field).all())

    def test_decoder_gradients_pass_through_level3(self):
        options = {**self.settings["model"], "level1_size": [8, 8, 4], "channels": [8, 12, 16]}
        volume = VolumeModel(options, self.settings["supervision"], self.settings["collector_root"])
        level2 = torch.randn(1, 12, *volume.sizes[1], requires_grad=True)
        level3 = torch.randn(1, 16, *volume.sizes[2], requires_grad=True)
        bounds = torch.tensor([[[-0.5, -0.5, 0.0], [0.5, 0.5, 0.5]]])
        selected = torch.zeros(1, *volume.sizes[0], dtype=torch.bool)
        selected[0, 0, 0, 0] = True
        with patch.object(volume, "encode", return_value=(level2, level3)):
            decoded = volume(None, None, None, None, bounds, (16, 16), selected)
        for loss in (decoded.occupancy[2].square().sum(), decoded.gaussians[0].color.square().sum()):
            grad2, grad3 = torch.autograd.grad(loss, (level2, level3), allow_unused=True, retain_graph=True)
            self.assertIsNone(grad2)
            self.assertGreater(grad3.abs().sum().item(), 0)
        grad2, grad3 = torch.autograd.grad(decoded.occupancy[3].sum(), (level2, level3), allow_unused=True)
        self.assertGreater(grad2.abs().sum().item(), 0)
        self.assertIsNone(grad3)

    def test_archive_to_reconstruction_gradient(self):
        settings = deepcopy(self.settings)
        settings["model"].update(level1_size=[8, 8, 4], channels=[8, 8, 8])
        root = settings["collector_root"]
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            write_archive(directory / "one.h5", seed=1, sizes={"overhead": (24, 24)}, textured=True)
            write_archive(directory / "two.h5", seed=2)
            write_archive(directory / "partial_modalities.h5", seed=3, missing_seg=True)
            entries, counts = discover(directory, root)
            self.assertEqual(counts["eligible_frames"], 2)
            self.assertEqual(counts["missing_fields"], {"front_left/seg_class": 1})
            splits = split_entries(entries, 0.5, 0, root)
            self.assertNotEqual(splits["train"][0]["identity"], splits["validation"][0]["identity"])
            dataset = ArchiveDataset(entries, root, open_files=settings["training"]["open_files_per_worker"],
                                     render_size=(16, 12))
            try:
                sample = dataset[0]
                loader = DataLoader(dataset, batch_size=1, num_workers=1, collate_fn=list,
                                    multiprocessing_context="spawn")
                self.assertEqual([len(batch) for batch in loader], [1, 1])
            finally:
                dataset.close()
        _, _, _, views, encoder = sample
        self.assertEqual(views["rgb"].shape, (6, 12, 16, 3))
        self.assertEqual(tuple(image.shape for image in encoder["rgb"]), ((24, 32, 3), (24, 32, 3), (24, 24, 3)))
        np.testing.assert_allclose([image[0, 0, 0] for image in encoder["rgb"]], [40, 64, 88], atol=1, rtol=0)
        np.testing.assert_allclose(encoder["K"][0], [[28, 0, 16], [0, 28, 12], [0, 0, 1]])
        model = nn.Module()
        model.dino = FixtureDino()
        volume = VolumeModel(settings["model"], settings["supervision"], root)
        losses = self.collector.load("src.model.world3d.encoder_decoder.losses")

        with (
            patch.object(losses, "reconstruction_terms", wraps=losses.reconstruction_terms) as render,
            patch.object(losses, "render_gaussians", wraps=losses.render_gaussians) as raster,
            patch.object(model.dino, "forward", wraps=model.dino.forward) as dino,
        ):
            terms, metrics = reconstruction(model, volume, sample, settings, torch.device("cpu"),
                                            backend="torch", training=True, predicted=0)
        torch.testing.assert_close(render.call_args.args[1][0].views["rgb"], torch.from_numpy(views["rgb"]).float() / 255)
        self.assertEqual([call.args[0].shape for call in dino.call_args_list], [(1, 2, 3, 24, 32), (1, 1, 3, 24, 24)])
        self.assertEqual((len(raster.call_args.args[6]), *raster.call_args.args[8:10]), (6, 16, 12))
        self.assertTrue(raster.call_args.kwargs["all_active"])
        self.assertTrue(raster.call_args.kwargs["rotation_orthonormal"])
        truth = render.call_args.args[1][0].occupied[2]
        finest_logits = truth.float()[None, None] * 2 - 1
        aux_logits = torch.full((1, 8, *volume.sizes[1]), -1.)
        with (
            torch.no_grad(),
            patch.object(volume.occupancy[2], "forward", return_value=finest_logits),
            patch.object(volume.aux_occ, "forward", return_value=aux_logits),
        ):
            _, validation = reconstruction(model, volume, sample, settings, torch.device("cpu"), backend="torch")
        heads = ("decoder_level3", "decoder_level2", "decoder_level1", "encoder_aux_level1")
        self.assertEqual({key for key in validation if key.startswith("occupancy_")},
                         {f"occupancy_{head}_{stat}" for head in heads for stat in ("precision", "recall", "iou")})
        self.assertEqual(validation["occupancy_decoder_level1_iou"].item(), 1.)
        self.assertEqual(validation["occupancy_encoder_aux_level1_iou"].item(), 0.)
        self.assertEqual(validation["generated_voxels"].item(), truth.sum().item())
        loss = sum(terms.values())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for query_round in volume.attention:
            self.assertGreater(query_round.offsets.weight.grad.abs().sum().item(), 0)
            for projection in (query_round.bias_query, query_round.bias_geometry, query_round.bias_key):
                self.assertGreater(projection.weight.grad.abs().sum().item(), 0)
        self.assertGreater(volume.aux_occ.weight.grad.abs().sum().item(), 0)
        for head in volume.occupancy:
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(volume.splats[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(metrics["generated_gaussians"].item(), 0)
        optimizer = torch.optim.AdamW(volume.parameters())
        before = volume.query.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, volume.query))

    def test_default_render_views_match_3dws(self):
        ViewCloudFrames = self.collector.load("data.world3d").ViewCloudFrames

        settings = self.settings
        root = settings["collector_root"]
        size = settings["training"]["render_size"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "native.h5"
            write_archive(path, seed=1, size=(848, 480),
                          sizes={"overhead": (512, 480), "front_left": (448, 480), "front_right": (448, 480)})
            entries, _ = discover(path, root)
            dataset = ArchiveDataset(entries, root, open_files=1, render_size=size)
            try:
                _, _, _, views, encoder = dataset[0]
            finally:
                dataset.close()
            with ViewCloudFrames(entries, render_size=size) as reference:
                for actual, expected in zip(views, reference[0][3], strict=True):
                    for name, array in expected.items():
                        np.testing.assert_array_equal(actual[name], array)
        self.assertEqual(tuple(image.shape for image in encoder["rgb"]),
                         ((480, 848, 3), (480, 848, 3), (480, 512, 3)))
        self.assertEqual([group["rgb"].shape for group in views],
                         [(1, 480, 848, 3), (2, 480, 448, 3), (1, 480, 512, 3), (2, 480, 848, 3)])
        np.testing.assert_allclose(encoder["K"][0], [[28, 0, 424], [0, 28, 240], [0, 0, 1]])
        np.testing.assert_array_equal(views[2]["rgb"][0], encoder["rgb"][2])
        np.testing.assert_array_equal(views[2]["K"][0], encoder["K"][2])

    def test_single_read_keeps_native_and_rendered_views(self):
        collector = self.settings["collector_root"]
        Reader = self.collector.load("data").ArrayArchiveReader
        arrays, metadata = Reader.array, Reader.metadata
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_archive(root / "one.h5", seed=1)
            write_archive(root / "two.h5", seed=2)
            entries, _ = discover(root, collector)
            with Reader(root / "one.h5") as archive:
                original = np.stack([arrays(archive, 0, f"{name}/rgb")
                                     for name in ("wrist_left", "wrist_right", "overhead")])
            for size in (None, [32, 24], [16, 12]):
                with self.subTest(size=size):
                    reads, calls = [], []

                    def read_array(archive, index, field, **kwargs):
                        reads.append(field)
                        return arrays(archive, index, field, **kwargs)

                    def read_metadata(archive, index):
                        calls.append(index)
                        return metadata(archive, index)

                    dataset = ArchiveDataset(entries, collector, open_files=1, render_size=size)
                    try:
                        with (
                            patch.object(Reader, "array", read_array),
                            patch.object(Reader, "metadata", read_metadata),
                            patch.object(h5py, "File", wraps=h5py.File) as opened,
                        ):
                            _, _, _, views, encoder = dataset[0]
                            handle = dataset.reader._archives[0].file
                            self.assertEqual(opened.call_count, 1)
                            self.assertEqual(calls, [0])
                            self.assertEqual(len(reads), len(set(reads)))
                            dataset[1]
                            self.assertFalse(handle.id.valid)
                            self.assertEqual(opened.call_count, 2)
                            self.assertEqual(len(dataset.reader._archives), 1)
                        render_shape = [24, 32] if size is None else list(reversed(size))
                        self.assertEqual(list(views["rgb"].shape[1:3]), render_shape)
                        np.testing.assert_array_equal(encoder["rgb"], original)
                        np.testing.assert_allclose(encoder["K"][0], [[28, 0, 16], [0, 28, 12], [0, 0, 1]])
                    finally:
                        dataset.close()

    def test_archive_index_reopens_only_changed_files_and_refreshes(self):
        collector = self.settings["collector_root"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            paths = [root / "a.h5", root / "b.h5"]
            for seed, path in enumerate(paths, 1):
                write_archive(path, seed=seed, frames=2)
            with patch.object(h5py, "File", wraps=h5py.File) as opened:
                baseline = discover(root, collector, cache_dir=cache)
                self.assertEqual(opened.call_count, 2)
                opened.reset_mock()
                self.assertEqual(discover(root, collector, cache_dir=cache), baseline)
                opened.assert_not_called()
                stat = paths[1].stat()
                os.utime(paths[1], ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
                self.assertEqual(discover(root, collector, cache_dir=cache), baseline)
                self.assertEqual([call.args[0] for call in opened.call_args_list], [paths[1]])
                opened.reset_mock()
                self.assertEqual(discover(root, collector, cache_dir=cache, refresh=True), baseline)
                self.assertEqual(opened.call_count, 2)

    def test_archive_scan_reports_corrupt_file_frame_and_field(self):
        collector = self.settings["collector_root"]
        codec = self.collector.load("data.array_codec")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = root / "invalid.h5"
            invalid.write_bytes(b"not HDF5")
            with self.assertRaisesRegex(ValueError, "invalid.h5"):
                discover(invalid, collector)
            for case in ("settings", "description", "frames", "metadata", "shape", "dtype", "calibration"):
                with self.subTest(case=case):
                    path = root / f"{case}.h5"
                    write_archive(path, seed=1, frames=2)
                    with h5py.File(path, "r+") as archive:
                        if case == "settings":
                            del archive.attrs[case]
                        elif case in ("description", "frames"):
                            del archive[case]
                        elif case == "metadata":
                            archive["frames/00000000/metadata"][()] = "broken json"
                        elif case == "calibration":
                            metadata = archive["frames/00000001/metadata"]
                            data = json.loads(metadata.asstr()[()])
                            data["calibration"]["overhead"]["width"] = 32.
                            metadata[()] = json.dumps(data)
                        else:
                            rgb = case == "shape"
                            field = "wrist_left/rgb" if rgb else "overhead/depth_valid"
                            group = archive["frames/00000000/arrays"]
                            del group[field]
                            bad = np.zeros((23, 32, 3) if rgb else (24, 32), dtype=np.uint8)
                            group.create_dataset(field, data=np.frombuffer(codec.encode_array(bad), np.uint8))
                    with self.assertRaises(ValueError) as caught:
                        discover(path, collector)
                    message = str(caught.exception)
                    self.assertIn(str(path), message)
                    if case in ("metadata", "shape", "dtype"):
                        self.assertIn("帧 0", message)
                    if case == "calibration":
                        self.assertIn("帧 1", message)
                        self.assertIn("overhead/calibration", message)
                    self.assertIn({"shape": "wrist_left/rgb", "dtype": "overhead/depth_valid"}.get(case, case), message)

    def test_relocated_validation_split_uses_archive_metadata(self):
        collector = self.settings["collector_root"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, moved = root / "original", root / "moved"
            original.mkdir()
            moved.mkdir()
            for seed in (1, 2):
                write_archive(original / f"{seed}.h5", seed=seed)
            entries, _ = discover(original, collector)
            for i, entry in enumerate(entries):
                source = Path(entry["path"])
                target = moved / f"{2-i}.h5"
                source.rename(target)
                os.utime(target, (1700000000, 1700000000))
                entry.pop("bundle_id")
                entry["mtime_ns"] = 0
            saved = {"manifest": {"validation": entries[:1]}}
            with self.assertRaisesRegex(FileNotFoundError, "--saved-split"):
                _validation_entries(saved, self.settings, None, False)
            restored = _validation_entries(saved, self.settings, moved, True)
            self.assertEqual(restored[0]["identity"], entries[0]["identity"])
            self.assertEqual(Path(restored[0]["path"]).name, "2.h5")
            available = _validation_entries(saved, self.settings, moved, False)
            self.assertEqual(len(available), 2)
            self.assertEqual([entry["identity"] for entry in rebind_entries(entries, available)],
                             [entry["identity"] for entry in entries])
            with self.assertRaisesRegex(ValueError, "重复匹配"):
                rebind_entries(entries, [*available, deepcopy(available[0])])
            changed = [{**entry, "size": entry["size"] + 1} for entry in available]
            with self.assertRaisesRegex(ValueError, "文件大小与元数据"):
                rebind_entries(entries, changed)

    def test_frame_order_uses_numeric_keys_and_preserves_saved_order(self):
        collector = self.settings["collector_root"]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "frames.h5"
            write_archive(source, seed=1, frames=3)
            with h5py.File(source, "r+") as archive:
                groups = archive["frames"]
                groups.move("00000000", "100000000")
                groups.move("00000001", "99999999")
                metadata = groups["100000000/metadata"]
                info = json.loads(metadata.asstr()[()])
                del info["calibration"]["extra"]
                metadata[()] = json.dumps(info)

            entries, _ = discover(source, collector)
            entry, = entries
            self.assertEqual(entry["frames"], [2, 99999999, 100000000])
            order = (0, 2, 1)
            saved = {**entry, "frames": [entry["frames"][index] for index in order],
                     "frame_cameras": [entry["frame_cameras"][index] for index in order]}
            rebound, = rebind_entries([saved], entries)
            self.assertEqual(rebound, saved)
            self.assertEqual(entry["frames"], [2, 99999999, 100000000])
            dataset = ArchiveDataset([rebound], collector, open_files=1, render_size=[16, 12])
            try:
                self.assertEqual([len(dataset[index][3]["rgb"]) for index in range(len(dataset))], [6, 5, 6])
            finally:
                dataset.close()
            altered = {**saved, "frame_cameras": entry["frame_cameras"]}
            with self.assertRaisesRegex(ValueError, "文件大小与元数据"):
                rebind_entries([altered], entries)

            current = "00000002"
            for invalid, detail in (("2", "00000002"), ("frame-two", "有效整数")):
                with self.subTest(key=invalid):
                    with h5py.File(source, "r+") as archive:
                        archive["frames"].move(current, invalid)
                    current = invalid
                    with self.assertRaises(ValueError) as caught:
                        discover(source, collector)
                    self.assertIn(str(source), str(caught.exception))
                    self.assertIn(repr(invalid), str(caught.exception))
                    self.assertIn(detail, str(caught.exception))

    def test_nonfinite_metrics_raise_readable_error(self):
        weights = self.settings["supervision"]["loss_weights"]
        losses = SimpleNamespace(summarize_render_metrics=lambda values: values)
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "训练或验证产生了非有限指标"):
                _summarize({**dict.fromkeys(weights, 0.), "rgb": value}, 1, 0., losses, weights)

    def test_occupancy_metrics_pool_counts_and_restore_frames_by_key(self):
        pred = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.float32) * 2 - 1
        truth = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.bool)
        targets = [SimpleNamespace(occupied=(label,) * 4) for label in truth]
        per_frame = [_occupancy_counts((scores[None],) * 4, [target])
                     for scores, target in zip(pred, targets, strict=True)]
        device = torch.device("cpu")
        sums = _MetricSums(device)
        sums.add({"rgb": torch.tensor(2.), "depth": torch.tensor(8.)}, 1, per_frame[0])
        restored = _MetricSums(device, sums.snapshot())
        self.assertEqual(restored.frames, 1)
        restored.add({"depth": torch.tensor(4.), "rgb": torch.tensor(6.)}, 1, per_frame[1])
        combined = _MetricSums(device)
        combined.add({"depth": torch.tensor(6.), "rgb": torch.tensor(4.)}, 2,
                     _occupancy_counts((pred,) * 4, targets))
        self.assertEqual(restored.snapshot(), combined.snapshot())
        self.assertEqual(restored.frames, 2)
        scores = _occupancy_rates(restored.occupancy)
        self.assertAlmostEqual(scores["occupancy_decoder_level1_iou"].item(), 0.2)
        self.assertAlmostEqual(scores["occupancy_decoder_level1_precision"].item(), 0.25)
        self.assertAlmostEqual(scores["occupancy_decoder_level1_recall"].item(), 0.5)
        with self.assertRaisesRegex(ValueError, "指标字段"):
            restored.add({"changed": torch.tensor(1.), "depth": torch.tensor(1.)}, 1, per_frame[0])

    def test_validation_precision_matches_checkpoint_or_explicit_override(self):
        state = {"version": VERSION, "settings": deepcopy(self.settings), "model": {}, "progress": {}, "encoder": {}}
        state["settings"]["training"]["precision"] = "bf16"
        with (
            patch("robotic_vision.training._load", side_effect=lambda path: deepcopy(state)),
            patch("robotic_vision.training._validation_entries"),
            patch("robotic_vision.training.require_cuda") as require,
            patch("robotic_vision.training.require_batched_renderer"),
            patch("robotic_vision.training._fingerprint", return_value={}),
            patch("robotic_vision.training.ArchiveLoader"),
            patch("robotic_vision.training.VisionModel") as build,
            patch("robotic_vision.training._epoch",
                  side_effect=lambda model, volume, loader, settings, device, **kwargs:
                  {"precision": settings["training"]["precision"]}),
        ):
            for override, expected in ((None, "bf16"), ("fp32", "fp32")):
                self.assertEqual(validate("weights.pt", precision=override)["precision"], expected)
                require.assert_called_with(expected)
                self.assertEqual(build.call_args.kwargs["device"], torch.device("cuda"))

    def test_dino_cache_uses_bf16_storage_and_separate_precision_keys(self):
        raw = torch.arange(24, dtype=torch.uint8).view(2, 3, 2, 2)
        images = raw.float() / 255
        with TemporaryDirectory() as directory:
            cache = DinoCache(directory, {"weights": "fixture"})
            bf16 = cache.encode(lambda batch: batch.float(), raw, images, "bf16")
            self.assertEqual(bf16.dtype, torch.bfloat16)
            with patch.object(cache, "_write", side_effect=AssertionError("应命中已保存的特征")):
                hit = cache.encode(lambda batch: self.fail("应复用 BF16 特征"), raw, images, "bf16")
            torch.testing.assert_close(hit, bf16, rtol=0, atol=0)
            fp32 = cache.encode(lambda batch: batch.float(), raw, images, "fp32")
            self.assertEqual(fp32.dtype, torch.float32)
            torch.testing.assert_close(fp32, images, rtol=0, atol=0)

    def test_gaussian_stretch_matches_main_project_at_extreme_aspect_ratio(self):
        package = self.collector.load("src.model.world3d.encoder_decoder")
        renderer = self.collector.load("src.model.world3d.encoder_decoder.renderer")
        upstream = self.collector.load("config").load_config()["world3d_encoder_decoder"]
        reference = package.PointCloudAutoencoder({**upstream, "grid_size": [8, 8, 8]})
        options = {**self.settings["model"], "level1_size": [8, 8, 8], "channels": [4, 4, 4]}
        volume = VolumeModel(options, self.settings["supervision"], self.settings["collector_root"])
        bounds = torch.tensor([[[0., 0., 0.], [0.4, 0.008, 0.008]]])
        selected = torch.zeros(1, 8, 8, 8, dtype=torch.bool)
        selected[0, 4, 4, 4] = True
        for head in (reference.splat_head, volume.splats[-1]):
            with torch.no_grad():
                head.weight.zero_()
                bias = head.bias.view(8, -1)
                bias[:, 3:6] = torch.tensor([-0.75, 0.75, 0.])
                bias[:, 6:12] = torch.tensor([1., 1., 0., -1., 1., 0.])
        expected, = reference._decode_gaussians(torch.zeros(1, reference.splat_hidden.in_features, 8, 8, 8),
                                                bounds, selected)
        field, = volume._gaussians(torch.zeros(1, 4, 8, 8, 8), bounds, selected)
        torch.testing.assert_close(field.world_stretch, expected.world_stretch)
        torch.testing.assert_close(field.world_stretch[0, 0], torch.tensor([50., 1., 1.]))
        axes = package.rotation_matrix(field.rotation, orthonormal=True)
        covariance = renderer.world_covariance(field.scale, axes, field.world_stretch)
        torch.testing.assert_close(covariance, renderer.world_covariance(
            expected.scale, package.rotation_matrix(expected.rotation, orthonormal=True), expected.world_stretch))
        self.assertGreater(covariance[0, 0, 0, 0].sqrt().item(), 0.0125)
        offset = bounds[0, 1] * (4.5 / 8) - field.center
        for matrices, covered in ((covariance, True), (renderer.world_covariance(field.scale, axes), False)):
            distance = (offset * torch.linalg.solve(matrices, offset[..., None]).squeeze(-1)).sum(-1)
            contribution = field.opacity * (-0.5 * distance).exp()
            self.assertEqual((contribution >= renderer._ALPHA_THRESHOLD).any().item(), covered)
        gradient, = torch.autograd.grad(covariance.sum(), volume.splats[-1].bias)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.)

    def test_gaussian_opacity_uses_3dws_range_and_soft_bound_penalty(self):
        options = self.settings["supervision"]
        volume = VolumeModel({"channels": [4, 4, 4], "level1_size": [4, 4, 4],
                              "offset_fractions": self.settings["model"]["offset_fractions"]},
                             options, self.settings["collector_root"])
        features = torch.zeros(1, 4, *volume.sizes[0])
        bounds = torch.tensor([[[0., 0., 0.], [1., 1., 1.]]])
        selected = torch.zeros(1, *volume.sizes[0], dtype=torch.bool)
        selected[0, 0, 0, 0] = True
        initial, = volume._gaussians(features, bounds, selected)
        torch.testing.assert_close(initial.opacity, torch.full_like(initial.opacity, options["opacity_init"]))
        with torch.no_grad():
            volume.splats[-1].bias.view(volume.splat_count, -1)[:, 12].copy_(
                torch.tensor([-100., -8., -5., 0., 1., 8., 50., 100.]))
        field, = volume._gaussians(features, bounds, selected)
        torch.testing.assert_close(field.opacity, 0.5 + 0.5 * field.opacity_logits.sigmoid(), rtol=0, atol=0)
        self.assertEqual(field.opacity.min().item(), 0.5)
        self.assertEqual(field.opacity.max().item(), 1.)
        losses = self.collector.load("src.model.world3d.encoder_decoder.losses")
        penalty = losses._opacity_bound_loss(field.opacity_logits, options["opacity_bounds"])
        gradient, = torch.autograd.grad(penalty, field.opacity_logits)
        self.assertGreater(penalty.item(), 0.)
        self.assertLess(gradient[0, 0].item(), 0.)
        self.assertEqual(gradient[0, 3:5].count_nonzero().item(), 0)
        self.assertGreater(gradient[0, -1].item(), 0.)

    def test_recover_best_closes_file_before_publish(self):
        checkpoints = self.collector.load("src.training.checkpoints")
        save_best = checkpoints.save_best

        with TemporaryDirectory() as directory:
            output = Path(directory)
            state = {"progress": {"step": 2, "best_step": 2, "best_score": 0.5, "history": []}}
            save_best(output, {"progress": {"step": 1, "best_step": 1, "best_score": 0.8, "history": []}})
            original_load = torch.load
            streams = []

            def read_best(stream, **kwargs):
                streams.append(stream)
                self.assertFalse(kwargs.get("mmap"))
                return original_load(stream, **kwargs)

            def check_closed(*args):
                self.assertTrue(streams[0].closed)
                save_best(*args)

            with (
                patch("robotic_vision.training.torch.load", side_effect=read_best),
                patch.object(checkpoints, "save_best", side_effect=check_closed),
            ):
                self.assertEqual(_recover_weights(output, state, checkpoints), {"best_step": 2, "best_score": 0.5})
            published = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(published["progress"]["best_step"], 2)

    def test_epoch_checkpoint_resume(self):
        scheduled_loss_weights = self.collector.load("src.model.world3d.encoder_decoder.losses").scheduled_loss_weights
        checkpoints = self.collector.load("src.training.checkpoints")
        save_training_checkpoint = checkpoints.save_training_checkpoint

        def model_for_test(settings, *, device=None):
            model = nn.Module()
            model.dino = FixtureDino()
            model.volume = VolumeModel(settings["model"], settings["supervision"], settings["collector_root"])
            with torch.no_grad():
                model.volume.splats[-1].bias.view(8, -1)[:, 12].fill_(-8)
            return model

        def stop_after_save(output, state, **kwargs):
            if kwargs["archive_epoch"] is None:
                return save_training_checkpoint(output, state, **kwargs)
            row = state["progress"]["history"][-1]
            self.assertEqual(row["metrics_version"], METRICS_VERSION)
            training, validation = row["training"], row["validation"]
            base = settings["supervision"]["loss_weights"]
            shared_terms = ("rgb", "depth", "coverage", "seg", "occupancy")
            scheduled = scheduled_loss_weights(settings["supervision"], 0, 2)
            self.assertGreater(training["opacity_bounds"], 0.)
            self.assertAlmostEqual(training["total"], sum(weight * training[key] for key, weight in scheduled.items()))
            self.assertAlmostEqual(validation["total"], validation["reconstruction_total"])
            for report in (training, validation):
                self.assertAlmostEqual(report["reconstruction_total"], sum(base[key] * report[key] for key in shared_terms))
            legacy_row = deepcopy(row)
            del legacy_row["metrics_version"]
            for split in ("training", "validation"):
                values = legacy_row[split]
                del values["reconstruction_total"]
                for index, head in enumerate(("decoder_level3", "decoder_level2", "decoder_level1", "encoder_aux_level1")):
                    for statistic in ("precision", "recall", "iou"):
                        values[f"occupancy_{index}_{statistic}"] = values.pop(f"occupancy_{head}_{statistic}")
            state["progress"]["history"][-1] = legacy_row
            save_training_checkpoint(output, state, **kwargs)
            raise InterruptedError("stop after epoch one")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, moved = root / "original", root / "moved"
            original.mkdir()
            moved.mkdir()
            for name, seed in (("one", 1), ("two", 2)):
                write_archive(original / f"{name}.h5", seed=seed)
            settings = deepcopy(self.settings)
            settings.update(data=str(original), output=str(root / "resumed"))
            settings["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
            settings["training"].update(epochs=2, num_workers=0, render_size=[16, 12])
            settings["training"]["augmentation"]["wrist_dropout"] = 1.
            device = torch.device("cpu")
            with (
                patch("robotic_vision.training.VisionModel", model_for_test),
                patch("robotic_vision.training._fingerprint", return_value={"fixture": "same"}),
                redirect_stdout(StringIO()),
            ):
                with patch.object(checkpoints, "save_training_checkpoint", stop_after_save):
                    with self.assertRaises(InterruptedError):
                        _train(settings, device, resume=False)
                legacy = torch.load(root / "resumed/last.pt", map_location="cpu", weights_only=True)
                legacy_row = legacy["progress"]["history"][0]
                del legacy["training_objective_version"]
                with patch("robotic_vision.training._load", return_value=legacy):
                    with self.assertRaisesRegex(ValueError, "训练目标版本不匹配"):
                        _train(settings, device, resume=True)
                old_objective = deepcopy(torch.load(root / "resumed/last.pt", map_location="cpu", weights_only=True))
                old_objective["training_objective_version"] = 2
                with patch("robotic_vision.training._load", return_value=old_objective):
                    with self.assertRaisesRegex(ValueError, "训练目标版本不匹配"):
                        _train(settings, device, resume=True)
                bad_groups = deepcopy(torch.load(root / "resumed/last.pt", map_location="cpu", weights_only=True))
                bad_groups["optimizer"]["param_groups"] = bad_groups["optimizer"]["param_groups"][:1]
                with patch("robotic_vision.training._load", return_value=bad_groups):
                    with self.assertRaisesRegex(ValueError, "优化器参数组与当前训练代码不兼容"):
                        _train(settings, device, resume=True)
                for path in original.glob("*.h5"):
                    target = moved / path.name
                    copyfile(path, target)
                    os.utime(target, (1700000000, 1700000000))
                settings["data"] = str(moved)
                settings["training"].update(num_workers=1, open_files_per_worker=1)
                progress = _train(settings, device, resume=True)
                self.assertEqual((progress["epoch"], progress["step"]), (2, 2))
                resumed = torch.load(root / "resumed/last.pt", map_location="cpu", weights_only=True)
                settings.update(output=str(root / "continuous"), data=str(original))
                settings["training"].update(num_workers=0)
                _train(settings, device, resume=False)
                continuous = torch.load(root / "continuous/last.pt", map_location="cpu", weights_only=True)
            rows = [json.loads(line) for line in (root / "resumed/metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0], legacy_row)
            self.assertEqual(rows[1]["metrics_version"], METRICS_VERSION)
            self.assertEqual(progress["best_score"], min(row["validation"]["total"] for row in rows))
            for field in ("online_model", "model"):
                for key, expected in continuous[field].items():
                    torch.testing.assert_close(resumed[field][key], expected, rtol=1e-5, atol=2e-7)
            torch.testing.assert_close(resumed["rng"]["cpu_rng"], continuous["rng"]["cpu_rng"], rtol=0, atol=0)
            self.assertEqual(len(list((root / "resumed").glob("epoch_*.pt"))), 2)
            self.assertTrue((root / "resumed/best.pt").is_file())

    def test_volume_adamw_param_groups_exempt_norms_biases_and_query(self):
        adamw_param_groups = self.collector.load("src.training.optimizer").adamw_param_groups
        warmup_cosine = self.collector.load("src.training.schedule").warmup_cosine

        model_cfg = {**self.settings["model"], "level1_size": [4, 4, 4], "channels": [8, 12, 16]}
        volume = VolumeModel(model_cfg, self.settings["supervision"], self.settings["collector_root"])
        groups = adamw_param_groups(volume, self.settings["training"]["weight_decay"])
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["weight_decay"], self.settings["training"]["weight_decay"])
        self.assertEqual(groups[1]["weight_decay"], 0.0)

        decay_ids = {id(param) for param in groups[0]["params"]}
        no_decay_ids = {id(param) for param in groups[1]["params"]}
        self.assertTrue(decay_ids.isdisjoint(no_decay_ids))
        self.assertEqual(decay_ids | no_decay_ids, {id(param) for param in volume.parameters()})

        for expected_decay in (
            volume.values.weight,
            volume.attention[0].offsets.weight,
            volume.attention[0].output.weight,
            volume.attention[0].bias_key.weight,
            volume.refine_queries[0][0].depthwise.weight,
            volume.level3[0].mix[1].weight,
            volume.down.weight,
            volume.up[0].weight,
            volume.splats[0].weight,
            volume.splats[2].weight,
        ):
            self.assertIn(id(expected_decay), decay_ids)

        for expected_no_decay in (
            volume.query,
            volume.attention[0].query_norm.weight,
            volume.attention[0].query_norm.bias,
            volume.attention[0].offsets.bias,
            volume.attention[0].scores.bias,
            volume.refine_queries[0][0].mix[0].weight,
            volume.refine_queries[0][0].mix[0].bias,
            volume.decoder_norm[0].weight,
            volume.decoder_norm[0].bias,
            volume.splats[0].bias,
            volume.splats[2].bias,
        ):
            self.assertIn(id(expected_no_decay), no_decay_ids)

        initial_query = volume.query.detach().clone()
        initial_offsets_bias = volume.attention[0].offsets.bias.detach().clone()
        initial_splat_bias = volume.splats[-1].bias.detach().clone()
        initial_values_weight = volume.values.weight.detach().clone()
        optimizer = torch.optim.AdamW(adamw_param_groups(volume, 0.5), lr=0.1)
        optimizer.zero_grad(set_to_none=True)
        for param in volume.parameters():
            param.grad = torch.zeros_like(param)
        optimizer.step()
        torch.testing.assert_close(volume.query, initial_query, rtol=0, atol=0)
        torch.testing.assert_close(volume.attention[0].offsets.bias, initial_offsets_bias, rtol=0, atol=0)
        torch.testing.assert_close(volume.splats[-1].bias, initial_splat_bias, rtol=0, atol=0)
        self.assertLess(volume.values.weight.abs().sum().item(), initial_values_weight.abs().sum().item())

        peak = self.settings["training"]["learning_rate"]
        floor = peak * 0.05
        optimizer = torch.optim.AdamW(adamw_param_groups(volume, 0.001), lr=peak)
        scheduler = warmup_cosine(optimizer, 10, 0.2, min_lr_ratio=0.05)
        rates = []
        for _ in range(13):
            rates.append([group["lr"] for group in optimizer.param_groups])
            self.assertEqual(rates[-1][0], rates[-1][1])
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(rates[1][0], peak)
        self.assertAlmostEqual(rates[2][0], peak)
        for step_rates in rates[10:]:
            self.assertEqual(step_rates, [floor, floor])

    def test_extend_completed_training_at_lr_floor(self):
        def model_for_test(settings, *, device=None):
            model = nn.Module()
            model.dino = FixtureDino()
            model.volume = VolumeModel(settings["model"], settings["supervision"], settings["collector_root"])
            return model

        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_archive(root / "one.h5", seed=1)
            write_archive(root / "two.h5", seed=2)
            settings = deepcopy(self.settings)
            settings.update(data=str(root), output=str(root / "training"))
            settings["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
            settings["training"].update(epochs=1, batch_size=1, accumulation_steps=1, num_workers=0, render_size=[16, 12])
            device = torch.device("cpu")
            with (
                patch("robotic_vision.training.VisionModel", model_for_test),
                patch("robotic_vision.training._fingerprint", return_value={"fixture": "same"}),
                redirect_stdout(StringIO()) as stdout,
            ):
                _train(settings, device, resume=False)
                path = root / "training/last.pt"
                old = torch.load(path, map_location="cpu", weights_only=True)
                floor = settings["training"]["min_lr_ratio"] * settings["training"]["learning_rate"]
                self.assertEqual(len(old["optimizer"]["param_groups"]), 2)
                for group in old["optimizer"]["param_groups"]:
                    self.assertAlmostEqual(group["lr"], floor)
                saved_bytes = path.read_bytes()
                _train(settings, device, resume=True)
                self.assertIn("已完成 1 轮，目标 1 轮", stdout.getvalue())
                self.assertEqual(path.read_bytes(), saved_bytes)
                metrics = path.with_name("metrics.jsonl")
                original_metrics = metrics.read_bytes()
                metrics.write_bytes(b"")
                path.with_name("best.pt").unlink()
                _train(settings, device, resume=True)
                self.assertEqual(metrics.read_bytes(), original_metrics)
                self.assertTrue(path.with_name("best.pt").is_file())
                settings["training"]["epochs"] = 3
                rates = []
                original_step = torch.optim.AdamW.step

                def record_rate(optimizer, *args, **kwargs):
                    rates.append([group["lr"] for group in optimizer.param_groups])
                    return original_step(optimizer, *args, **kwargs)

                with (
                    patch.object(torch.optim.AdamW, "step", record_rate),
                    patch("robotic_vision.training._epoch", wraps=_epoch) as epochs,
                ):
                    progress = _train(settings, device, resume=True)
                self.assertEqual((progress["epoch"], progress["step"]), (3, 3))
                self.assertEqual(rates, [[floor, floor], [floor, floor]])
                self.assertEqual([call.kwargs["total_steps"] for call in epochs.call_args_list], [1, 1, 1, 1])
                extended = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(extended["schedule_total_steps"], 1)
                self.assertEqual(extended["scheduler"]["last_epoch"], 3)

    def test_batched_encoding_cache_and_persistent_workers(self):
        settings = deepcopy(self.settings)
        settings["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
        settings["training"].update(batch_size=3, num_workers=1, render_size=[16, 12])
        device = torch.device("cpu")
        model = nn.Module()
        model.dino = FixtureDino()
        volume = VolumeModel(settings["model"], settings["supervision"], settings["collector_root"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_archive(root / "one.h5", seed=1, frames=2)
            write_archive(root / "two.h5", seed=2, size=(48, 32), sizes={"overhead": (32, 32)})
            entries, _ = discover(root, settings["collector_root"])
            loader = ArchiveLoader(entries, settings, device, training=False)
            try:
                loader.reset(1)
                first, = list(loader)
                workers = tuple(loader._iterator._workers)
                loader.reset(2)
                second, = list(loader)
                self.assertEqual(tuple(loader._iterator._workers), workers)
                self.assertEqual([len(clouds) for clouds, *_ in second], [2, 1])
            finally:
                loader.close()
            self.assertFalse(any(worker.is_alive() for worker in workers))
            cache = DinoCache(root / "cache", {"weights": "test"})
            with (
                torch.no_grad(),
                patch("robotic_vision.training._compute_precision", return_value="bf16"),
                patch.object(model.dino, "forward", wraps=model.dino.forward) as encode,
                patch.object(volume, "forward", wraps=volume.forward) as forward,
            ):
                for group in first:
                    _reconstruction_group(model, volume, group, settings, device, backend="torch",
                                          training=False, predicted=1, cache=cache)
                self.assertEqual([call.args[0].shape[:2] for call in encode.call_args_list], [(2, 3), (1, 2), (1, 1)])
                self.assertEqual([call.args[0][0][1].shape[0] for call in forward.call_args_list], [2, 1])
                self.assertTrue(all(tokens.dtype == torch.bfloat16 for call in forward.call_args_list
                                    for _, tokens in call.args[0]))
                for group in first:
                    _reconstruction_group(model, volume, group, settings, device, backend="torch",
                                          training=False, predicted=1, cache=cache)
                self.assertEqual(encode.call_count, 3)
                _reconstruction_group(model, volume, first[0], settings, device, backend="torch",
                                      training=True, predicted=0.5, cache=cache)
                self.assertEqual(encode.call_count, 4)
                self.assertEqual(forward.call_args.kwargs["use_truth"].shape, (2,))
                self.assertTrue(all(tokens.dtype == torch.bfloat16 for _, tokens in forward.call_args.args[0]))
                settings["training"]["augmentation"].update(brightness=0., color_gain=0.)
                _reconstruction_group(model, volume, first[0], settings, device, backend="torch",
                                      training=True, predicted=0, cache=cache)
                self.assertEqual(encode.call_count, 4)
                different_weights = DinoCache(root / "cache", {"weights": "different"})
                _reconstruction_group(model, volume, first[0], settings, device, backend="torch",
                                      training=False, predicted=1, cache=different_weights)
                self.assertEqual(encode.call_count, 5)

    def test_resume_from_step_with_accumulation_tail(self):
        settings = deepcopy(self.settings)
        settings["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
        settings["training"].update(epochs=1, batch_size=2, accumulation_steps=2, num_workers=0,
                                    render_size=[16, 12], checkpoint_every=1, log_every=1)
        checkpoints = self.collector.load("src.training.checkpoints")
        save = checkpoints.save_training_checkpoint

        def make_model(config, *, device=None):
            model = nn.Module()
            model.dino = FixtureDino()
            model.volume = VolumeModel(config["model"], config["supervision"], config["collector_root"])
            return model

        def stop_after_step(output, state, **kwargs):
            save(output, state, **kwargs)
            if kwargs["archive_epoch"] is None and state["progress"]["step"] == 1:
                raise InterruptedError("interrupted after accumulation window")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_archive(root / "one.h5", seed=1, frames=7)
            write_archive(root / "two.h5", seed=2, frames=7)
            settings.update(data=str(root), output=str(root / "resumed"))
            device = torch.device("cpu")
            with (
                patch("robotic_vision.training.VisionModel", make_model),
                patch("robotic_vision.training._fingerprint", return_value={"fixture": "same"}),
                redirect_stdout(StringIO()),
            ):
                with patch.object(checkpoints, "save_training_checkpoint", stop_after_step):
                    with self.assertRaises(InterruptedError):
                        _train(settings, device, resume=False)
                partial = torch.load(root / "resumed/last.pt", weights_only=True)
                self.assertEqual(partial["progress"]["epoch"], 0)
                self.assertEqual(partial["progress"]["in_epoch"]["cursor"], 4)
                self.assertIsNone(partial["archive_epoch"])
                step_log = root / "resumed/steps.jsonl"
                with step_log.open("a", encoding="utf-8") as stream:
                    stream.write('{"step": 2, "stale": true}\n')
                _train(settings, device, resume=True)
                resumed = torch.load(root / "resumed/last.pt", weights_only=True)
                settings["output"] = str(root / "continuous")
                _train(settings, device, resume=False)
                continuous = torch.load(root / "continuous/last.pt", weights_only=True)

            self.assertEqual(resumed["progress"]["step"], 2)
            self.assertEqual(resumed["schedule_total_steps"], 2)
            self.assertNotIn("in_epoch", resumed["progress"])
            rows = [json.loads(line) for line in step_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["frames"] for row in rows], [4, 3])
            self.assertEqual([row["step"] for row in rows], [1, 2])
            self.assertTrue(all(row["grad_norm"] > 0 for row in rows))
            for key in ("online_model", "model", "optimizer"):
                torch.testing.assert_close(resumed[key], continuous[key], rtol=1e-5, atol=2e-7)
            for key in ("scheduler", "rng"):
                torch.testing.assert_close(resumed[key], continuous[key], rtol=0, atol=0)
            report = resumed["progress"]["history"][0]["training"]
            expected = continuous["progress"]["history"][0]["training"]
            for key, value in expected.items():
                if key != "seconds":
                    if value is None or isinstance(value, str):
                        self.assertEqual(report[key], value)
                    else:
                        self.assertAlmostEqual(report[key], value, places=6)

    def test_cuda_batch_renderer_matches_single_scene(self):
        if torch.version.cuda is None or not torch.cuda.is_available():
            self.skipTest("需要 CUDA 和 gsplat")
        require_batched_renderer()
        device = torch.device("cuda")
        package = "src.model.world3d.encoder_decoder"
        renderer = self.collector.load(package + ".renderer")
        geometry = self.collector.load(package + ".model")
        settings = {**self.settings["supervision"], "sh_degree": 1}
        fields, views = [], []
        for count, cameras, shift in ((2, 2, -0.12), (1, 1, 0.17), (0, 2, 0.)):
            center = torch.tensor([[shift + 0.08 * item, 0.07, 1.] for item in range(count)],
                                  device=device).reshape(count, 1, 3).requires_grad_()
            scale = torch.full_like(center, 0.12).requires_grad_()
            rotation = torch.tensor([1., 0., 0., 0., 1., 0.], device=device).expand(count, 1, 6).clone().requires_grad_()
            opacity = torch.full((count, 1), 0.65, device=device, requires_grad=True)
            color = torch.full((count, 1, 4, 3), shift, device=device, requires_grad=True)
            semantic = torch.tensor([0.2, 0.4, 0.3, 0.1], device=device).expand(count, 1, 4).clone().requires_grad_()
            stretch = torch.tensor([2., 1., 1.], device=device).expand(count, 1, 3) if count != 1 else None
            fields.append(geometry.GaussianGrid(center, scale, rotation, opacity, color, semantic,
                                                rotation_orthonormal=True, world_stretch=stretch))
            matrices = torch.eye(4, device=device).repeat(cameras, 1, 1)
            matrices[:, 0, 3] = torch.arange(cameras, device=device) * 0.05
            intrinsic = torch.tensor([[14., 0., 8.], [0., 14., 6.], [0., 0., 1.]], device=device)
            views.append({"viewmat": matrices, "K": intrinsic.repeat(cameras, 1, 1)})
        batched = _render_group(renderer, fields, views, 12, 16, settings)
        reference = [renderer.render_gaussians(
            field.center, field.scale, field.rotation, field.opacity, field.color, field.semantic,
            view["viewmat"], view["K"], 16, 12, sh_degree=1, near_plane=settings["depth_near_m"],
            far_plane=settings["depth_far_m"], backend="gsplat", all_active=True, rotation_orthonormal=True,
            world_stretch=field.world_stretch,
        ) for field, view in zip(fields, views, strict=True)]

        def values(rendered):
            return (rendered.rgb, rendered.depth, rendered.semantic, rendered.alpha)

        for actual, expected in zip(batched, reference, strict=True):
            torch.testing.assert_close(values(actual), values(expected), rtol=1e-4, atol=1e-5)
        self.assertGreater(batched[0].alpha.max().item(), 0.)
        self.assertEqual(batched[-1].alpha.count_nonzero().item(), 0)
        inputs = [value for field in fields for value in
                  (field.center, field.scale, field.rotation, field.opacity, field.color, field.semantic)]
        grad = torch.autograd.grad(sum(value.square().sum() for frame in batched for value in values(frame)), inputs)
        expected_grad = torch.autograd.grad(sum(value.square().sum() for frame in reference for value in values(frame)),
                                            inputs)
        torch.testing.assert_close(grad, expected_grad, rtol=2e-3, atol=1e-4)

    def test_packed_renderer_masks_padded_fields_and_cameras(self):
        package = "src.model.world3d.encoder_decoder"
        renderer = self.collector.load(package + ".renderer")
        geometry = self.collector.load(package + ".model")
        settings = {**self.settings["supervision"], "sh_degree": 1}
        fields, views = [], []
        for scene, (count, cameras) in enumerate(((2, 2), (0, 2), (1, 1))):
            center = torch.zeros(count, 1, 3)
            center[..., 2] = 1
            semantic = F.one_hot(torch.full((count, 1), scene), num_classes=4).float()
            rotation = torch.tensor([1., 0., 0., 0., 1., 0.]).expand(count, 1, 6)
            fields.append(geometry.GaussianGrid(center, torch.full_like(center, 0.1), rotation,
                                                torch.full((count, 1), 0.4), torch.zeros(count, 1, 4, 3),
                                                semantic, rotation_orthonormal=True,
                                                world_stretch=torch.tensor([2., 1., 1.]) if scene == 0 else None))
            views.append({"viewmat": torch.eye(4).repeat(cameras, 1, 1), "K": torch.eye(3).repeat(cameras, 1, 1)})

        def project(means, covars, quats, scales, viewmats, intrinsics, width, height, **kwargs):
            self.assertEqual(means.shape, (2, 2, 3))
            self.assertEqual(viewmats.shape, (2, 2, 4, 4))
            self.assertTrue(kwargs["packed"])
            self.assertIsNone(quats)
            self.assertIsNone(scales)
            torch.testing.assert_close(covars[0, 0], torch.tensor([0.04, 0., 0., 0.01, 0., 0.01]))
            batches, cameras, ids = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(2)).unbind(1)
            return batches, cameras, ids, torch.ones(8, 2, dtype=torch.int32), torch.zeros(8, 2), torch.ones(8), \
                torch.zeros(8, 3), None

        def tiles(means, radii, depths, tile_size, tile_width, tile_height, *, packed, n_images, image_ids, gaussian_ids):
            self.assertEqual(n_images, 4)
            rows = radii[:, 0].nonzero(as_tuple=True)[0]
            self.assertEqual(rows.tolist(), [0, 1, 2, 3, 4])
            return radii, image_ids, rows

        def offsets(images, n_images, tile_width, tile_height):
            return images, n_images

        def rasterize(means, conics, colors, opacity, width, height, tile_size, offsets, rows, *, packed):
            images, n_images = offsets
            pixels = torch.zeros(n_images, 8).index_add(0, images[rows], colors[rows] * opacity[rows, None])
            alpha = torch.zeros(n_images, 1).index_add(0, images[rows], opacity[rows, None])
            return pixels[:, None, None], alpha[:, None, None]

        fake = SimpleNamespace(fully_fused_projection=project, isect_tiles=tiles, isect_offset_encode=offsets,
                               rasterize_to_pixels=rasterize)
        inputs = [tuple(value.requires_grad_() for value in
                        (field.center, field.scale, field.rotation, field.opacity, field.color, field.semantic))
                  for field in fields]
        with patch.dict(sys.modules, gsplat=fake):
            actual = _render_group(renderer, fields, views, 1, 1, settings)
        self.assertEqual([len(frame.rgb) for frame in actual], [2, 2, 1])
        torch.testing.assert_close(actual[0].semantic[:, 0, 0], torch.tensor([[0.8, 0., 0., 0.]]).expand(2, 4))
        torch.testing.assert_close(actual[2].semantic[:, 0, 0], torch.tensor([[0., 0., 0.4, 0.]]))
        empty = actual[1]
        tensors = (empty.rgb, empty.depth, empty.semantic, empty.alpha)
        self.assertTrue(all(tensor.count_nonzero().item() == 0 for tensor in tensors))
        gradients = torch.autograd.grad(sum(tensor.sum() for tensor in tensors), (*inputs[1], *inputs[0], *inputs[2]),
                                        allow_unused=True)
        torch.testing.assert_close(gradients[:6], tuple(torch.zeros_like(value) for value in inputs[1]))
        self.assertTrue(all(gradient is None for gradient in gradients[6:]))

    def test_batched_render_loss_adapter_reuses_reference_losses(self):
        settings = deepcopy(self.settings)
        settings["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
        device = torch.device("cpu")
        package = "src.model.world3d.encoder_decoder"
        losses = self.collector.load(package + ".losses")
        renderer = self.collector.load(package + ".renderer")
        model = nn.Module()
        model.dino = FixtureDino()
        volume = VolumeModel(settings["model"], settings["supervision"], settings["collector_root"])
        with TemporaryDirectory() as directory:
            source = Path(directory) / "one.h5"
            write_archive(source, seed=1, frames=2, sizes={"overhead": (24, 24)})
            entries, _ = discover(source, settings["collector_root"])
            dataset = ArchiveDataset(entries, settings["collector_root"], open_files=1, render_size=None)
            try:
                group, = collate_frames([dataset[0], dataset[1]])
            finally:
                dataset.close()

        def reference_group(renderer_module, fields, views, height, width, supervision, *, prepared=None):
            self.assertIsNotNone(prepared)
            self.assertEqual(len(prepared), len(fields))
            return [renderer_module.render_gaussians(
                field.center, field.scale, field.rotation, field.opacity, field.color, field.semantic,
                view["viewmat"], view["K"], width, height, sh_degree=supervision["sh_degree"],
                near_plane=supervision["depth_near_m"], far_plane=supervision["depth_far_m"], backend="torch",
                all_active=True, rotation_orthonormal=True, world_stretch=field.world_stretch,
            ) for field, view in zip(fields, views, strict=True)]

        with torch.no_grad(), patch("robotic_vision.rendering._render_group", side_effect=reference_group) as render:
            actual = _reconstruction_group(model, volume, group, settings, device, backend="gsplat",
                                           training=False, predicted=1)
            expected = _reconstruction_group(model, volume, group, settings, device, backend="torch",
                                             training=False, predicted=1)
        self.assertEqual(render.call_count, 2)
        self.assertEqual(len(render.call_args.args[1]), 2)
        self.assertIs(losses.render_gaussians, renderer.render_gaussians)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_runtime_backend_config_validation_and_resume_contract(self):
        from robotic_vision.config import validate_config
        from robotic_vision.training import _resume_settings

        for bad in ("triton", "invalid"):
            cfg = deepcopy(self.settings)
            cfg["model"]["attention_backend"] = bad
            with self.assertRaisesRegex(ValueError, "attention_backend"):
                validate_config(cfg)
        for bad in (0, -1, True, 1.5):
            cfg = deepcopy(self.settings)
            cfg["training"]["prefetch_batches"] = bad
            with self.assertRaisesRegex(ValueError, "prefetch_batches"):
                validate_config(cfg)
        for bad in (-1, True, "1"):
            cfg = deepcopy(self.settings)
            cfg["training"]["validation_num_workers"] = bad
            with self.assertRaisesRegex(ValueError, "validation_num_workers"):
                validate_config(cfg)
        for key in ("packed_gaussians", "prefetch_validation"):
            cfg = deepcopy(self.settings)
            cfg["training"][key] = 1
            with self.assertRaisesRegex(ValueError, key):
                validate_config(cfg)
        for key, bad in (("ssim_backend", "triton"), ("gaussian_feature_backend", "cuda")):
            cfg = deepcopy(self.settings)
            cfg["supervision"][key] = bad
            with self.assertRaisesRegex(ValueError, key):
                validate_config(cfg)

        changed = deepcopy(self.settings)
        changed["model"]["attention_backend"] = "cuda_fused"
        changed["training"].update(prefetch_batches=4, validation_num_workers=0,
                                   prefetch_validation=True, packed_gaussians=True)
        changed["supervision"].update(ssim_backend="cuda", gaussian_feature_backend="triton")
        self.assertEqual(_resume_settings(changed), _resume_settings(self.settings))

    def test_dino_cache_encode_missing_skips_prepare_on_hit(self):
        class CountingDino(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1))
                self.calls = 0

            def forward(self, rgb):
                self.calls += 1
                return rgb.mean(dim=(1, 2, 3, 4), keepdim=True).expand(rgb.shape[0], 3, 2, 2, 2)

        with TemporaryDirectory() as directory:
            dino = CountingDino()
            cache = DinoCache(directory, "fixture")
            raw = torch.stack((torch.full((3, 4, 4, 3), 10, dtype=torch.uint8),
                               torch.full((3, 4, 4, 3), 20, dtype=torch.uint8)))
            prepare_calls = []

            def prepare(missing):
                prepare_calls.append(list(missing))
                subset = raw if len(missing) == len(raw) else raw[missing]
                return subset.movedim(-1, 2).float().div_(255)

            first = cache.encode_missing(dino, raw, torch.device("cpu"), "fp32", prepare)
            self.assertEqual(prepare_calls, [[0, 1]])
            self.assertEqual(dino.calls, 1)

            # 全部命中时不得调用 prepare 或重新编码。
            second = cache.encode_missing(dino, raw, torch.device("cpu"), "fp32", prepare)
            self.assertEqual(prepare_calls, [[0, 1]])
            self.assertEqual(dino.calls, 1)
            torch.testing.assert_close(second, first, rtol=0, atol=0)

            # 仅一帧缺失时只传缺失帧索引并保持原顺序。
            mixed = torch.stack((raw[0], torch.full((3, 4, 4, 3), 30, dtype=torch.uint8)))
            third = cache.encode_missing(
                dino, mixed, torch.device("cpu"), "fp32",
                lambda missing: (prepare_calls.append(list(missing)), mixed[missing].movedim(-1, 2).float().div_(255))[1],
            )
            self.assertEqual(prepare_calls[-1], [1])
            self.assertEqual(dino.calls, 2)
            torch.testing.assert_close(third[0], first[0], rtol=0, atol=0)

    def test_calibrated_attention_cpu_fallback_for_cuda_backends(self):
        torch.manual_seed(0)
        ref = CalibratedAttention(16, (0.1,) * 3, backend="torch")
        tokens = torch.randn(1, 3, 16, 4, 4)
        grid = torch.rand(1, 5, 3)
        bounds = torch.tensor([[[-0.4, -0.4, 0.0], [0.4, 0.4, 0.4]]])
        K = torch.tensor([[[16.0, 0.0, 32.0], [0.0, 16.0, 32.0], [0.0, 0.0, 1.0]]]).expand(1, 3, 3, 3)
        view = torch.eye(4).expand(1, 3, 4, 4)
        near_far = torch.tensor([[[0.01, 3.0]]]).expand(1, 3, 2)
        pixels, in_depth, geometry = project_centers(grid, K, view, near_far, bounds)
        query = torch.randn(1, 5, 16)
        ref_out = ref(query, tokens, pixels, in_depth, geometry, ((64, 64),) * 3)
        for backend in ("cuda", "cuda_fused"):
            alt = CalibratedAttention(16, (0.1,) * 3, backend=backend)
            alt.load_state_dict(ref.state_dict())
            got = alt(query, tokens, pixels, in_depth, geometry, ((64, 64),) * 3)
            torch.testing.assert_close(got, ref_out, rtol=0, atol=0)

    def test_archive_loader_validation_workers_and_validate_num_workers(self):
        with TemporaryDirectory() as directory:
            for seed in (1, 2):
                write_archive(Path(directory) / f"ep_{seed}.h5", seed=seed, frames=1)
            entries, _ = discover(directory, self.settings["collector_root"])
            cfg = deepcopy(self.settings)
            cfg["training"].update(num_workers=2, validation_num_workers=0, prefetch_batches=3)
            train_loader = ArchiveLoader(entries, cfg, torch.device("cpu"), training=True)
            val_loader = ArchiveLoader(entries, cfg, torch.device("cpu"), training=False)
            try:
                self.assertEqual(train_loader.num_workers, 2)
                self.assertEqual(train_loader.prefetch_factor, 3)
                self.assertEqual(val_loader.num_workers, 0)
            finally:
                train_loader.close()
                val_loader.close()
        for bad in (-1, True, "0"):
            with self.assertRaisesRegex(ValueError, "num_workers"):
                validate("unused.pt", num_workers=bad)

    def test_compile_encoder_uses_grouped_token_device_and_buffer_contract(self):
        from robotic_vision.model import group_views

        grouped = list(group_views([torch.zeros(1, 3, 16, 24), torch.zeros(1, 3, 16, 24), torch.zeros(1, 3, 16, 16)],
                                   ((16, 24), (16, 24), (16, 16))))
        self.assertEqual([indices for indices, _ in grouped], [(0, 1), (2,)])
        self.assertTrue(all(isinstance(indices, tuple) for indices, _ in grouped))

        attention = CalibratedAttention(8, self.settings["model"]["offset_fractions"])
        self.assertNotIn("offset_fractions", attention.state_dict())
        attention.bfloat16()
        self.assertEqual(attention.offset_fractions.dtype, torch.float32)
        torch.testing.assert_close(attention.offset_fractions,
                                   torch.tensor(self.settings["model"]["offset_fractions"], dtype=torch.float32))

        options = {**self.settings["model"], "level1_size": [4, 4, 4], "channels": [4, 4, 4], "compile_encoder": True}
        volume = VolumeModel(options, self.settings["supervision"], self.settings["collector_root"])
        compiler = volume.collector.load("src.training.compile")
        seen = []
        sentinel = object()
        fake_tokens = (((0, 1), SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))),
                       ((2,), SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))))
        with (
            patch.object(compiler, "resolve_compile",
                         side_effect=lambda mode, dev: (seen.append((mode, dev)), True)[1]),
            patch.object(compiler, "compile_callable",
                         side_effect=lambda fn, dynamic=False: (seen.append(("compile", dynamic)),
                                                                lambda *a, **kw: (sentinel, a, kw))[1]),
        ):
            out = volume.encode(fake_tokens, None, None, None, None, ((16, 24), (16, 24), (16, 16)))
        self.assertEqual(seen, [("auto", torch.device("cuda", 0)), ("compile", False)])
        self.assertIs(out[0], sentinel)
        self.assertIs(out[1][0], fake_tokens)
        with patch.object(volume, "_encode", return_value="eager") as eager:
            out = volume.encode(fake_tokens, None, None, None, None, ((16, 24), (16, 24), (16, 16)),
                                allow_compile=False)
        self.assertEqual(out, "eager")
        eager.assert_called_once()

    def test_cuda_reconstruction_reuses_world_covariance_across_resolution_groups(self):
        from robotic_vision.rendering import cuda_reconstruction_terms

        package = "src.model.world3d.encoder_decoder"
        renderer = self.collector.load(package + ".renderer")
        losses = self.collector.load(package + ".losses")
        geometry = self.collector.load(package + ".model")
        settings = {**self.settings["supervision"], "sh_degree": 1}

        def make_field(shift):
            center = torch.tensor([[[shift, 0.05, 1.0]]], requires_grad=True)
            scale = torch.full((1, 1, 3), 0.12, requires_grad=True)
            rotation = torch.tensor([[[1., 0., 0., 0., 1., 0.]]], requires_grad=True)
            opacity = torch.full((1, 1), 0.65, requires_grad=True)
            color = torch.zeros(1, 1, 4, 3, requires_grad=True)
            semantic = torch.tensor([[[0.2, 0.4, 0.3, 0.1]]], requires_grad=True)
            stretch = torch.tensor([[[1.5, 1.0, 1.0]]])
            return geometry.GaussianGrid(center, scale, rotation, opacity, color, semantic,
                                         rotation_orthonormal=True, world_stretch=stretch)

        fields = (make_field(-0.1), make_field(0.1))
        eye = torch.eye(4)[None]
        intrinsic = torch.tensor([[[8., 0., 2.], [0., 8., 2.], [0., 0., 1.]]])
        group_a = {"rgb": torch.zeros(1, 2, 2, 3), "depth": torch.ones(1, 2, 2),
                   "depth_valid": torch.ones(1, 2, 2, dtype=torch.bool), "seg": torch.ones(1, 2, 2, dtype=torch.long),
                   "viewmat": eye, "K": intrinsic}
        group_b = {"rgb": torch.zeros(1, 3, 2, 3), "depth": torch.ones(1, 3, 2),
                   "depth_valid": torch.ones(1, 3, 2, dtype=torch.bool), "seg": torch.ones(1, 3, 2, dtype=torch.long),
                   "viewmat": eye, "K": intrinsic}
        bounds = torch.tensor([[0., 0., 0.], [1., 1., 1.]])
        sizes = ((4, 4, 4), (2, 2, 2), (1, 1, 1))
        targets = [losses.RenderTargets(torch.tensor([[0.5, 0.5, 0.5]]), torch.full((1, 3), 128, dtype=torch.uint8),
                                        sizes, bounds, views=(group_a, group_b)) for _ in range(2)]
        decoded = geometry.DecoderOutput([torch.zeros(2, *shape) for shape in reversed(sizes)], fields)

        def fake_project(means, covars, quats, scales, viewmats, Ks, width, height, **_kw):
            batch, slots = means.shape[:2]
            cams = viewmats.shape[1]
            b_ids = torch.arange(batch).repeat_interleave(cams * slots)
            c_ids = torch.arange(cams).repeat_interleave(slots).repeat(batch)
            g_ids = torch.arange(slots).repeat(batch * cams)
            radii = torch.ones((len(g_ids), 2), dtype=torch.int32)
            conics = covars[..., :3].reshape(-1, 3).repeat_interleave(cams, dim=0)
            return b_ids, c_ids, g_ids, radii, torch.zeros(len(g_ids), 2), torch.ones(len(g_ids)), conics, None

        def fake_tiles(means2d, radii, depths, tile_size, tw, th, *, packed, n_images, image_ids, gaussian_ids):
            rows = (radii[:, 0] > 0).nonzero(as_tuple=True)[0]
            return radii, image_ids[rows], rows

        def fake_raster(means2d, conics, values, opacity, width, height, tile_size, offsets, rows, *, packed):
            images, n_images = offsets
            weight = (opacity[rows] + conics[rows].sum(dim=-1) * 0.01)[:, None]
            pixels = torch.zeros(n_images, values.shape[-1]).index_add(0, images, values[rows] * weight)
            alpha = torch.zeros(n_images, 1).index_add(0, images, opacity[rows, None])
            return (pixels[:, None, None].expand(-1, height, width, -1).contiguous(),
                    alpha[:, None, None].expand(-1, height, width, -1).contiguous())

        fake_gsplat = SimpleNamespace(fully_fused_projection=fake_project, isect_tiles=fake_tiles,
                                      isect_offset_encode=lambda images, n, tw, th: (images, n),
                                      rasterize_to_pixels=fake_raster)
        with (
            patch.dict(sys.modules, gsplat=fake_gsplat),
            patch.object(renderer, "_world_covariance_packed", wraps=renderer._world_covariance_packed) as cov_spy,
        ):
            terms, _ = cuda_reconstruction_terms(self.collector, losses, decoded, targets, settings, training=True)
            grads = torch.autograd.grad(terms["rgb"], [field.scale for field in fields])
        # 2 帧 × 2 个分辨率组，协方差只需每帧计算一次（共 2 次而非 4 次）。
        self.assertEqual(cov_spy.call_count, 2)
        self.assertTrue(all(grad.abs().sum().item() > 0 for grad in grads))

    def test_shared_split_and_loader_match_3dws_across_epochs(self):
        world3d = self.collector.load("data.world3d")
        CloudOrder = self.collector.load("src.training.world3d.encoder_decoder.cloud_batches").CloudOrder
        episode_ends = self.collector.load("src.training.episode_sampling").episode_ends
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (1, 2, 3, 4):
                write_archive(root / f"ep_{seed}.h5", seed=seed, frames=7 + seed % 2)
            copyfile(root / "ep_1.h5", root / "ep_1_dup.h5")
            entries, _ = discover(root, self.settings["collector_root"])
            robotic_splits = split_entries(entries, 0.25, 11, self.settings["collector_root"], frame_stride=2)
            ref_splits = world3d.split_view_episodes(root, 0.25, 11, frame_stride=2)
            for name in ("train", "validation"):
                self.assertEqual(
                    [(e["identity"], e["frames"], e["frame_cameras"]) for e in robotic_splits[name]],
                    [(e["identity"], e["frames"], e["frame_cameras"]) for e in ref_splits[name]],
                )
            for mode in ("episode_blocks", "global"):
                with self.subTest(mode=mode):
                    cfg = deepcopy(self.settings)
                    cfg["training"].update(seed=17, batch_size=2, num_workers=0, shuffle_mode=mode,
                                           shuffle_block_frames=2, shuffle_buffer_blocks=2)
                    loader = ArchiveLoader(robotic_splits["train"], cfg, torch.device("cpu"), training=True)
                    ends = episode_ends(ref_splits["train"])
                    ref_order = CloudOrder(ends, {
                        "shuffle_mode": mode, "shuffle_block_frames": 2, "shuffle_buffer_blocks": 2,
                    })
                    try:
                        for epoch in range(1, 4):
                            loader.reset(epoch, 0)
                            ref_order.reset(17 + epoch - 1, 0)
                            self.assertEqual(list(loader.sampler), list(ref_order))
                    finally:
                        loader.close()

    def test_sampling_config_validation_and_resume_contract(self):
        from robotic_vision.config import validate_config
        from robotic_vision.training import _resume_settings

        for key in ("frame_stride", "shuffle_block_frames", "shuffle_buffer_blocks"):
            for bad in (0, -1, True, 1.5):
                cfg = deepcopy(self.settings)
                cfg["training"][key] = bad
                with self.assertRaisesRegex(ValueError, key):
                    validate_config(cfg)
        for bad in ("random", "", 1):
            cfg = deepcopy(self.settings)
            cfg["training"]["shuffle_mode"] = bad
            with self.assertRaisesRegex(ValueError, "shuffle_mode"):
                validate_config(cfg)

        zero_val = deepcopy(self.settings)
        zero_val["training"]["validation_fraction"] = 0.0
        validate_config(zero_val)

        changed = deepcopy(self.settings)
        changed["training"].update(shuffle_mode="global", shuffle_block_frames=16, shuffle_buffer_blocks=2)
        self.assertEqual(_resume_settings(changed), _resume_settings(self.settings))

        legacy = deepcopy(self.settings)
        del legacy["training"]["frame_stride"]
        self.assertEqual(_resume_settings(legacy), _resume_settings(self.settings))

        strided = deepcopy(self.settings)
        strided["training"]["frame_stride"] = 2
        self.assertNotEqual(_resume_settings(strided), _resume_settings(self.settings))

    def test_frame_stride_training_resume_and_validation_entries(self):
        checkpoints = self.collector.load("src.training.checkpoints")
        save = checkpoints.save_training_checkpoint

        def make_model(config, *, device=None):
            model = nn.Module()
            model.dino = FixtureDino()
            model.volume = VolumeModel(config["model"], config["supervision"], config["collector_root"])
            return model

        def stop_after_first_step(output, state, **kwargs):
            save(output, state, **kwargs)
            if kwargs["archive_epoch"] is None and state["progress"]["step"] == 1:
                raise InterruptedError("stop mid epoch")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, moved = root / "original", root / "moved"
            original.mkdir()
            moved.mkdir()
            for seed in (1, 2):
                write_archive(original / f"{seed}.h5", seed=seed, frames=5)
            settings = deepcopy(self.settings)
            settings.update(data=str(original), output=str(root / "resumed"))
            settings["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
            settings["training"].update(
                epochs=2, batch_size=1, accumulation_steps=1, num_workers=0, render_size=[16, 12],
                frame_stride=2, shuffle_mode="episode_blocks", shuffle_block_frames=2, shuffle_buffer_blocks=2,
                checkpoint_every=1, log_every=1,
            )
            device = torch.device("cpu")
            with (
                patch("robotic_vision.training.VisionModel", make_model),
                patch("robotic_vision.training._fingerprint", return_value={"fixture": "same"}),
                redirect_stdout(StringIO()),
            ):
                with patch.object(checkpoints, "save_training_checkpoint", stop_after_first_step):
                    with self.assertRaises(InterruptedError):
                        _train(settings, device, resume=False)
                partial = torch.load(root / "resumed/last.pt", map_location="cpu", weights_only=True)
                self.assertEqual(partial["sampling"], {
                    "shuffle_mode": "episode_blocks", "shuffle_block_frames": 2, "shuffle_buffer_blocks": 2,
                })
                self.assertEqual(partial["manifest"]["train"][0]["frames"], [0, 2, 4])
                self.assertEqual(partial["manifest"]["validation"][0]["frames"], [0, 2, 4])

                bad_stride = deepcopy(settings)
                bad_stride["training"]["frame_stride"] = 1
                with self.assertRaisesRegex(ValueError, "续训配置不匹配"):
                    _train(bad_stride, device, resume=True)

                for path in original.glob("*.h5"):
                    target = moved / path.name
                    copyfile(path, target)
                    os.utime(target, (1700000000, 1700000000))
                resumed_cfg = deepcopy(settings)
                resumed_cfg["data"] = str(moved)
                resumed_cfg["training"].update(shuffle_mode="global", shuffle_block_frames=99)
                _train(resumed_cfg, device, resume=True)
                resumed = torch.load(root / "resumed/last.pt", map_location="cpu", weights_only=True)
                self.assertEqual(resumed["sampling"], partial["sampling"])

                settings["output"] = str(root / "continuous")
                _train(settings, device, resume=False)
                continuous = torch.load(root / "continuous/last.pt", map_location="cpu", weights_only=True)

            self.assertEqual(resumed["progress"]["step"], 6)
            for key in ("online_model", "model", "optimizer"):
                torch.testing.assert_close(resumed[key], continuous[key], rtol=1e-5, atol=2e-7)
            for key in ("scheduler", "rng"):
                torch.testing.assert_close(resumed[key], continuous[key], rtol=0, atol=0)

            for path in original.glob("*.h5"):
                path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "--saved-split"):
                _validation_entries(continuous, settings, None, False)
            restored = _validation_entries(continuous, settings, moved, True)
            self.assertEqual(restored[0]["frames"], [0, 2, 4])
            external = _validation_entries(continuous, settings, moved, False)
            self.assertEqual(len(external), 2)
            self.assertTrue(all(entry["frames"] == [0, 1, 2, 3, 4] for entry in external))

    def test_zero_validation_fraction_and_single_identity_training(self):
        def make_model(config, *, device=None):
            model = nn.Module()
            model.dino = FixtureDino()
            model.volume = VolumeModel(config["model"], config["supervision"], config["collector_root"])
            return model

        for case in ("zero_fraction", "single_identity"):
            with self.subTest(case=case), TemporaryDirectory() as directory:
                root = Path(directory)
                seeds = (1, 2) if case == "zero_fraction" else (1,)
                for seed in seeds:
                    write_archive(root / f"{seed}.h5", seed=seed, frames=2)
                settings = deepcopy(self.settings)
                settings.update(data=str(root), output=str(root / "out"))
                settings["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
                settings["training"].update(
                    epochs=1, batch_size=1, accumulation_steps=1, num_workers=0,
                    prefetch_validation=True, render_size=[16, 12],
                    validation_fraction=0.0 if case == "zero_fraction" else 0.5,
                )
                with (
                    patch("robotic_vision.training.VisionModel", make_model),
                    patch("robotic_vision.training._fingerprint", return_value={"fixture": "same"}),
                    redirect_stdout(StringIO()),
                ):
                    progress = _train(settings, torch.device("cpu"), resume=False)
                self.assertEqual(progress["epoch"], 1)
                self.assertIsNone(progress["history"][0]["validation"])
                self.assertFalse((root / "out/best.pt").exists())
                self.assertTrue((root / "out/last.pt").is_file())
                self.assertTrue((root / "out/epoch_000001.pt").is_file())
                saved = torch.load(root / "out/last.pt", map_location="cpu", weights_only=True)
                self.assertEqual(saved["manifest"]["validation"], [])
                with self.assertRaisesRegex(ValueError, "--data"):
                    _validation_entries(saved, settings, None, False)
                with self.assertRaisesRegex(ValueError, "--saved-split"):
                    _validation_entries(saved, settings, root, True)
                self.assertEqual(len(_validation_entries(saved, settings, root, False)), len(seeds))

    def test_prefetch_validation_yields_all_frames_on_first_epoch(self):
        prefetch = self.collector.load("src.training.validation_prefetch")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (1, 2):
                write_archive(root / f"{seed}.h5", seed=seed, frames=2)
            entries, _ = discover(root, self.settings["collector_root"])
            cfg = deepcopy(self.settings)
            cfg["training"].update(batch_size=1, num_workers=1, validation_num_workers=1,
                                   prefetch_validation=True, render_size=[16, 12])
            train_loader = ArchiveLoader(entries[:1], cfg, torch.device("cpu"), training=True)
            val_loader = ArchiveLoader(entries[1:], cfg, torch.device("cpu"), training=False)
            try:
                train_view, val_view = prefetch.prefetch_first_validation(train_loader, val_loader)
                train_view.reset(1, 0)
                train_batches = list(train_view)
                self.assertEqual(len(train_batches), 2)
                # 首轮验证未调用 val_loader.reset，预启动迭代器仍须产出全部验证帧。
                val_batches = list(val_view)
                self.assertEqual(len(val_batches), 2)
            finally:
                train_loader.close()
                val_loader.close()

    def test_legacy_checkpoint_without_sampling_resumes_with_legacy_order(self):
        checkpoints = self.collector.load("src.training.checkpoints")
        save = checkpoints.save_training_checkpoint

        def make_model(config, *, device=None):
            model = nn.Module()
            model.dino = FixtureDino()
            model.volume = VolumeModel(config["model"], config["supervision"], config["collector_root"])
            return model

        def stop_after_first_step(output, state, **kwargs):
            save(output, state, **kwargs)
            if kwargs["archive_epoch"] is None and state["progress"]["step"] == 1:
                raise InterruptedError("stop legacy run")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (1, 2):
                write_archive(root / f"{seed}.h5", seed=seed, frames=4)
            legacy_cfg = deepcopy(self.settings)
            legacy_cfg.update(data=str(root), output=str(root / "legacy"))
            legacy_cfg["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
            legacy_cfg["training"].update(
                epochs=1, batch_size=1, accumulation_steps=1, num_workers=0, render_size=[16, 12],
                shuffle_mode="legacy_global", checkpoint_every=1, log_every=1,
            )
            device = torch.device("cpu")
            with (
                patch("robotic_vision.training.VisionModel", make_model),
                patch("robotic_vision.training._fingerprint", return_value={"fixture": "same"}),
                redirect_stdout(StringIO()),
            ):
                with patch.object(checkpoints, "save_training_checkpoint", stop_after_first_step):
                    with self.assertRaises(InterruptedError):
                        _train(legacy_cfg, device, resume=False)
                legacy_path = root / "legacy/last.pt"
                old = torch.load(legacy_path, map_location="cpu", weights_only=True)
                del old["sampling"]
                for key in ("frame_stride", "shuffle_mode", "shuffle_block_frames", "shuffle_buffer_blocks"):
                    del old["settings"]["training"][key]
                torch.save(old, legacy_path)

                resumed_cfg = deepcopy(legacy_cfg)
                resumed_cfg["training"].update(
                    shuffle_mode="episode_blocks", shuffle_block_frames=2, shuffle_buffer_blocks=2,
                )
                _train(resumed_cfg, device, resume=True)
                resumed = torch.load(legacy_path, map_location="cpu", weights_only=True)

                continuous_cfg = deepcopy(legacy_cfg)
                continuous_cfg["output"] = str(root / "continuous")
                _train(continuous_cfg, device, resume=False)
                continuous = torch.load(root / "continuous/last.pt", map_location="cpu", weights_only=True)

            self.assertEqual(resumed["sampling"], {"shuffle_mode": "legacy_global"})
            for key in ("online_model", "model", "optimizer"):
                torch.testing.assert_close(resumed[key], continuous[key], rtol=1e-5, atol=2e-7)
            for key in ("scheduler", "rng"):
                torch.testing.assert_close(resumed[key], continuous[key], rtol=0, atol=0)

    def test_step_budget_config_and_cli_validation(self):
        from robotic_vision.__main__ import main
        from robotic_vision.config import validate_config

        cfg = deepcopy(self.settings)
        cfg["training"].update(
            epochs=None, total_steps=20, max_steps=10, warmup_steps=4,
            validate_every=5, checkpoint_every_epochs=0, checkpoint_every_steps=5,
        )
        cfg["supervision"]["gs_grid_schedule"].update(warmup_steps=2, full_prediction_steps=10)
        cfg["supervision"]["loss_curriculum"]["ramp_steps"] = 6
        validate_config(cfg)

        for field, bad in (
            ("total_steps", 0), ("max_steps", -1), ("warmup_steps", 20),
            ("validate_every", -1), ("checkpoint_every_epochs", -1), ("checkpoint_every_steps", -1),
        ):
            broken = deepcopy(cfg)
            broken["training"][field] = bad
            with self.assertRaises(ValueError):
                validate_config(broken)
        both_none = deepcopy(cfg)
        both_none["training"].update(epochs=None, total_steps=None)
        with self.assertRaises(ValueError):
            validate_config(both_none)

        captured = {}
        with (
            patch("robotic_vision.training.train", lambda s, *, resume=False: captured.update(settings=s, resume=resume)),
        ):
            self.assertEqual(main(["train", "--total-steps", "12", "--max-steps", "4"]), 0)
        self.assertEqual(captured["settings"]["training"]["total_steps"], 12)
        self.assertEqual(captured["settings"]["training"]["max_steps"], 4)
        self.assertFalse(captured["resume"])

    def test_step_budget_training_resume_and_extension(self):
        def make_model(config, *, device=None):
            model = nn.Module()
            model.dino = FixtureDino()
            model.volume = VolumeModel(config["model"], config["supervision"], config["collector_root"])
            return model

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (1, 2):
                write_archive(root / f"{seed}.h5", seed=seed, frames=2)
            cfg = deepcopy(self.settings)
            cfg.update(data=str(root), output=str(root / "step-run"))
            cfg["model"].update(level1_size=[4, 4, 4], channels=[4, 4, 4])
            cfg["training"].update(
                epochs=None, total_steps=5, max_steps=3, batch_size=1, accumulation_steps=1,
                num_workers=0, render_size=[16, 12], warmup_steps=1,
                validate_every=2, checkpoint_every=0, checkpoint_every_epochs=0, checkpoint_every_steps=2,
                log_every=1,
            )
            cfg["supervision"]["gs_grid_schedule"].update(warmup_steps=1, full_prediction_steps=3)
            cfg["supervision"]["loss_curriculum"]["ramp_steps"] = 3
            device = torch.device("cpu")
            with (
                patch("robotic_vision.training.VisionModel", make_model),
                patch("robotic_vision.training._fingerprint", return_value={"fixture": "same"}),
                redirect_stdout(StringIO()) as stdout,
            ):
                first = _train(cfg, device, resume=False)
                self.assertEqual(first["step"], 3)
                run_dir = root / "step-run"
                self.assertEqual(sorted(p.name for p in run_dir.glob("step_*.pt")), ["step_000002.pt"])
                self.assertEqual(list(run_dir.glob("epoch_*.pt")), [])

                # 禁止在步数与轮数模式之间切换续训。
                switched = deepcopy(cfg)
                switched["training"].update(epochs=2, total_steps=None)
                with self.assertRaisesRegex(ValueError, "模式间切换"):
                    _train(switched, device, resume=True)

                cfg["training"]["max_steps"] = 0
                resumed = _train(cfg, device, resume=True)
                baseline_cfg = deepcopy(cfg)
                baseline_cfg["output"] = str(root / "step-baseline")
                _train(baseline_cfg, device, resume=False)

                # 已完成后重复续训应给出完成提示并跳过训练。
                _train(cfg, device, resume=True)
                self.assertIn("已完成 5 步，目标 5 步", stdout.getvalue())

                # 延长 total_steps 应在 LR 下限继续训练且保留原 schedule_total_steps。
                floor = cfg["training"]["min_lr_ratio"] * cfg["training"]["learning_rate"]
                cfg["training"]["total_steps"] = 6
                rates = []
                original_step = torch.optim.AdamW.step

                def record_rate(optimizer, *args, **kwargs):
                    rates.append([group["lr"] for group in optimizer.param_groups])
                    return original_step(optimizer, *args, **kwargs)

                with patch.object(torch.optim.AdamW, "step", record_rate):
                    extended = _train(cfg, device, resume=True)

            left = torch.load(root / "step-run/step_000005.pt", map_location="cpu", weights_only=True)
            right = torch.load(root / "step-baseline/step_000005.pt", map_location="cpu", weights_only=True)
            for key, expected in right["model"].items():
                torch.testing.assert_close(left["model"][key], expected, rtol=1e-5, atol=2e-7)
            self.assertEqual(resumed["step"], 5)
            self.assertEqual(extended["step"], 6)
            self.assertEqual(rates, [[floor, floor]])
            self.assertEqual(
                torch.load(root / "step-run/last.pt", map_location="cpu", weights_only=True)["schedule_total_steps"],
                5,
            )
            self.assertEqual(
                sorted(p.name for p in (root / "step-run").glob("step_*.pt")),
                ["step_000002.pt", "step_000004.pt", "step_000005.pt", "step_000006.pt"],
            )
            rows = [json.loads(line) for line in (root / "step-run/metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["step"] for row in rows], [2, 3, 4, 5, 6])
            self.assertFalse(rows[-1].get("partial", False))


if __name__ == "__main__":
    unittest.main()
