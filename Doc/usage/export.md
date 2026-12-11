# Export arrays and videos

[Documentation index](../../README.md) · [简体中文](export.zh-CN.md)

`export` generates a compact numerical `arrays.h5` archive, a combined video, and a manifest by default. `--preview-only` writes the video and manifest, with three preview images in combined mode. When you select nonconsecutive frames, videos follow the same selection order. The manifest records the original frame indices and timestamps, and the combined video displays the time.

```powershell
$episode = 'path/to/push-t-episode.h5'  # Replace with the source episode path
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only
.\.venv\Scripts\python.exe -m src.cli export $episode --frames 0,30,60 --no-video --output output/numeric-example
```

## Numerical export

```powershell
# Export compressed depth, flow, masks, and lossless physics from an episode or dataset directory.
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/compact --no-video --modalities depth,flow

# Export per-frame NPY/PNG. Choose both to write both formats for comparison.
.\.venv\Scripts\python.exe -m src.cli export $episode --output output/npy --array-format npy --no-video
```

Compact numerical export with video disabled skips display image generation. When settings match, export validates and reuses modality, physics, and baseline payloads directly, before decoding anything or initializing a simulator. The automatic depth display range reads only the first depth frame, mask, and referenced baseline for each camera. A fixed range skips those reads. New modalities are quantized once. Changing an encoding representation at the same precision works directly with the integer codes. Frame reading and baseline preparation avoid redundant restoration, physics fields load on demand, and optical-flow backfilling looks up frames directly by source index. Output uses `schema_version=2` and `array_archive_version=3` with the original dtypes, units, and precision.

[Encoding, precision, and Python reading](../data/archives.md)

## Push T videos

The combined layout places RGB and depth on top, with semantic segmentation, optical flow, tabletop force, and the four side-force views below at half width. The default layout shows optical flow and retains the underlying instance labels. Choose `--instance-view instance` for the instance view or `--instance-view both` for both. Titles are placed outside the main views, and the views preserve camera position, field of view, framing, and original frames. `export.layout.main_width` sets the main panel width and defaults to 256.

```powershell
# Write a separate video for each modality.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --output output/exports/separate

# Render only the requested camera modalities.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --modalities rgb,depth,seg_semantic,flow --output output/exports/cameras

# Generate the combined video and separate videos in one export.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode both --output output/exports/both

# Show instance segmentation. Select both to include optical flow as well.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --instance-view instance --output output/exports/instances
```

The default standalone camera videos are `videos/overhead/rgb.mp4`, `depth.mp4`, `seg_semantic.mp4`, and `flow.mp4`, at the original resolution and without overlays. Enabling the instance view adds `seg_instance.mp4`. Force surfaces have separate `videos/force/<surface>/fn.mp4`, `fu.mp4`, and `fv.mp4` files, each at the resolution of its force map. The default scene yields 19 separate videos. `--video-mode both` adds one combined video. All videos use the same frame count and order. With an explicit `--modalities` list, `seg_instance` selects instance segmentation and `flow` selects optical flow. `seg` is an alias for both segmentation modalities.

## 3DWS videos

```powershell
$world3dEpisode = 'path/to/3dws-episode.h5'  # Replace with the source episode path
.\.venv\Scripts\python.exe -B -m src.cli export $world3dEpisode --output output/world3d-preview --preview-only
```

The combined video shows recorded camera views, the colored point cloud, dense contact-force maps for the four inner finger pads, and frame timestamps. Use `--modalities robot/finger_contact_field --video-mode separate` to export Fn, Fu, and Fv separately. `export.finger_contact_scale_n` sets the full-scale display value in newtons per cell. Select `--modalities point_cloud` for the point cloud alone, or `--video-mode both` to save separate views alongside the combined video. Standalone point-cloud views default to 512×512, configurable with `export.point_cloud_view_size`. Lower-frequency camera and depth-derived point-cloud views reuse the most recent sample and display its source frame index.

3DWS video playback defaults to the source episode's recording rate. To change playback speed, pass `export.video_fps` in an explicit YAML override.

## Batch export

Pass a dataset directory as input to export episodes in a batch and use `--output` to specify the destination.

```powershell
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/exports/batch --preview-only --video-mode separate
```

The batch exporter searches recursively for source `.h5` and `.hdf5` episodes. It preserves relative subdirectories and names each output directory after the source file stem. For example, `datasets/episode_a.h5` writes to `batch/episode_a/` and `datasets/group_b/episode_a.h5` writes to `batch/group_b/episode_a/`. Each episode directory has its own `manifest.json` and `videos/`. If the destination is inside the dataset, the scan excludes the output subtree.

Batch mode accepts `--config`, `--frames`, `--modalities`, `--no-video`, and all three video modes. Frame selection applies independently to each episode, with negative indices relative to that episode's end. Each episode uses its own saved data settings. Display settings come from the current defaults, with explicit overrides applied last. Matching derived caches in the episode directory are reused automatically. The input scan skips derived caches, including renamed ones, incomplete recordings, and unrelated HDF5 files. `--derived` is available only for single-episode export.

The terminal reports per-episode progress. `batch_manifest.json` at the output root records source-to-destination mappings, success counts, skip reasons, and failure details. Corrupt input, missing assets, out-of-range frames, or output conflicts are reported per episode and processing continues. If any episode fails, the CLI returns a nonzero exit code. Use a new destination for revised settings because the exporter protects existing episode outputs. Rerunning updates only the batch manifest for outputs that already exist. An empty input scan or a conflicting output mapping fails before export starts.

```powershell
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/parallel-export --no-video --workers 2
```

## Flow, label, and depth colors

The flow colors are fixed across the video. Hue represents direction, rightward motion is red, saturation increases with displacement, stationary pixels are white, and invalid pixels are black. `export.flow_display.max_displacement_px` sets the saturation threshold in pixels and defaults to 12. Lower it to reveal smaller movements. `export.instance_view` accepts `flow`, `instance`, and `both`. Both options use the current display defaults or explicit overrides. The pipeline reuses saved flow or matching caches. For missing flow, it renders unquantized geometry depth from exact frame states. `modalities.flow.enabled/every` controls online storage. Reconstruction and export can also calculate flow. During collection, each new output frame supplies the forward pair for the previous one. The terminal frame stores an invalid result.

Semantic and instance labels use the same deterministic ID-to-RGB mapping. Background ID 0 is black. For positive IDs, set `h = (id × 0.618033988749895) mod 1`, convert `HSV(h, 0.75, 0.95)` to RGB, and round to uint8. These label colors are independent of randomized object appearance. Default instance IDs are 1 for the tabletop, 2 for all walls, 3 for the target, 4 for the T, and 5 for the pusher. Clutter IDs follow creation order, with spheres at 6–11 and boxes at 12–17. IDs are stable within an episode. Clutter IDs and appearances can vary independently across episodes. Historical data uses its saved instance table.

Instances of the same semantic class share a color. External scenes define their classes in `SceneSpec.entities`. The export manifest records the actual classes and both RGB mappings in `semantic_classes` and `label_coloring`.

| Semantic ID | Class | RGB / hex |
| --- | --- | --- |
| 0 | Background or unregistered entity | 0, 0, 0 / #000000 |
| 1 | `table` (tabletop) | 61, 114, 242 / #3D72F2 |
| 2 | `walls` (all barriers) | 167, 242, 61 / #A7F23D |
| 3 | `target` (goal marker) | 242, 61, 220 / #F23DDC |
| 4 | `t` (T-shaped rigid body) | 61, 242, 212 / #3DF2D4 |
| 5 | `pusher` (pushing block) | 242, 159, 61 / #F29F3D |
| 6 | `sphere` (clutter spheres) | 106, 61, 242 / #6A3DF2 |
| 7 | `box` (clutter boxes) | 68, 242, 61 / #44F23D |

The default depth palette, `spectrum`, interpolates per pixel between RGB color stops, from blue-violet at the far end through cyan and teal to yellow at the near end. The display range adds a 2 cm margin to each end of the first frame's valid depth range, with gamma set to 1.0. Each camera uses a single range and palette throughout the video, so depth on curved and sloped surfaces stays visually comparable between frames. The range, color stops, gamma, video dimensions, source channels, and class table are recorded in the manifest. To share a display mapping across episodes, set a fixed range.

```yaml
export:
  depth_range_m: [1.20, 1.32]
  depth_display: {mode: fixed, gamma: 1.0, near_bright: true, palette: spectrum}
```

Save the override and pass it to `export --config <file.yaml>`, or edit `export` in `config/default.yaml` for future exports. Export uses the current palette even if the episode stores an older one. Use `color_stops` to customize `spectrum`, `palette: gray` for grayscale, or `palette: heatmap` for the original heatmap. Increasing `padding_m` softens contrast. Layout and color settings preserve the image reconstruction cache. Separate videos use H.264 with yuv444p. Depth videos visualize normalized depth, and segmentation videos show pseudocolored labels. The numerical arrays decode at the precision stored in the archive.

[Optical-flow array semantics](../data/archives.md)

## Configuration precedence

Export settings come from three sources.

| Settings | Default source or priority |
| --- | --- |
| `export.*` settings for palettes, colors, display ranges, layouts, destinations, video encoding, and playback | Current `config/default.yaml` |
| Collection, data processing, and storage settings such as `simulation`, `scene`, `cameras`, `modalities`, `force`, and `storage` | Configuration saved in the episode |
| Explicit `--config`, CLI options, or Python API `cfg` | Applied last, at highest priority |

To apply new display settings, export to a new directory using the existing recordings and reconstruction caches. Existing output directories are protected. Push T playback FPS comes from the current display settings. Source timestamps come from the archived frames.

Relative paths resolve from the repository root. Absolute paths are also supported.
