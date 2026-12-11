# HDF5 archives and numerical encoding

[Documentation index](../../README.md) · [简体中文](archives.zh-CN.md)

## Episode format and readers

Online collection, filling in metadata-only episodes, reconstruction, and compact export all use `ArrayArchiveWriter`.

| Item | Contract for new episode files |
| --- | --- |
| Format | `schema_version=2`, `array_archive_version=3`. Arrays, physics, and metadata are indexed by source frame, with shared baselines. |
| RGB, depth, and optical flow | 6-bit RGB, baseline depth residuals, and quantized sparse optical flow. |
| Labels, force maps, and physics | Lossless storage with the original dtypes, shapes, and units. |
| Scene assets | The archive embeds the complete model for standalone state restoration and rerendering. |
| Readers | `EpisodeReader` and `FrameResolver` for scenes, `ArrayArchiveReader` for direct numerical access. Both interfaces support online and offline results. |

Metadata-only collection uses the same structure and leaves modality arrays empty until they are generated. Given the same scene state and precision, online and offline results have identical decoded modality values and encoded payloads. Total file size can vary with provenance, sampling settings, timing statistics, and cache identity attributes. Existing modalities are reused first, so repeated export at the same precision does not accumulate quantization error. Legacy lossless episodes, standalone numerical archives in versions 1 and 2, and older derived caches remain readable. Reconstruction and export can create a new unified archive while leaving source files intact.

Even with all optional modalities disabled, every output frame stores the full integration state, `qacc`, `qacc_warmstart`, entity motion, raw contact positions, forces and torques, and changes to model properties. The simulation and output rates follow the configuration. Only output frames are stored.

Dense force maps are **estimates weighted by penetration and constrained by solver resultants**. Each cell stores the normal force and two tangential components, in newtons, distributed over the contact area. The cell values represent the load distribution implied by the solver and geometry. [Architecture and data contract (Chinese)](../architecture/push-t-sensors.md#稠密力场契约)

[Detailed HDF5 layout (Chinese)](../architecture/episode-format.md#回合头与字段布局)

## Writing and memory

Push T defaults to `storage.write_mode: episode`. The collector copies raw arrays and events into memory. At episode end it batch-encodes them, builds an in-memory HDF5 image, writes a partial file in one application-level write, and atomically publishes it after closing it. The operating system may split the write into multiple disk requests. The shared scene asset ZIP is saved once at initialization. Compact export also accumulates the selected frames for `arrays.h5`, reuses matching payloads, and encodes and writes the remaining arrays at the end.

`storage.encoding_workers: 4` controls parallel array encoding at episode end. Set it to 1 for serial encoding. A single writer per episode performs all HDF5 operations in order. For multi-episode collection, `storage.overlap_episodes: true` overlaps encoding and writing the previous episode with physics and rendering for the next. At most one episode runs in the background. OpenGL stays on the main thread, and the collection command waits for all files to publish and propagates background errors. Single-episode and stream collection are synchronous. Set the flag to false to disable overlap. Depth and segmentation share one draw and readback, reducing full-modality rendering from three passes to two. Optical flow reuses unquantized geometry and matching static projections and checks occlusions on every frame. Collection, reconstruction, and export share these implementations. [Reconstruction and export benchmarks (Chinese)](../performance/push-t.md)

Size the memory budget using uncompressed arrays. One 512×512 camera recording all modalities including optical flow for 20 seconds at 30 Hz needs about 4.4 GiB of modality buffers, plus physics, events, and temporary memory for the compressed HDF5 image. The default camera is 256×256. With overlap enabled, up to two episodes' raw buffers can be resident at once. Disable overlap if memory is limited. `write_mode: stream` appends frames incrementally in the same compact format. `flush_every` applies only in stream mode. On a catchable error, the episode writer attempts to save complete accumulated frames as an unfinished partial file. A forced termination or power loss leaves the in-memory episode with no recoverable prefix on disk.

Encoding workers group array jobs by frame and prefetch up to `2 × storage.encoding_workers` frames. One thread writes each HDF5 file. `storage.episode_workers` and `export.episode_workers` control the number of independent episode processes and default to 1. Use `--workers 2` for two processes in collection or directory export. This creates no additional caches or copies. For collection, multiprocessing replaces cross-episode overlap. Each process owns one episode buffer and its own model, GL context, and HDF5 file. On Windows, call this functionality from external Python under `if __name__ == '__main__':`. The CLI already provides this guard.

3DWS collection requires `storage.write_mode: episode` and encodes arrays during collection. See the collection guide for its data and quota settings.

[3DWS collection](world3d.md)

## Numerical encoding and precision

Depth uses a baseline rendered with only the `table` and `walls` classes. The encoder quantizes measured and baseline depth separately, then computes integer differences to avoid compounded rounding. It stores nonzero residuals and a NaN mask and deduplicates each distinct baseline within the archive. Per-frame camera calibration and baseline geometry pose, size, and color identify the baseline. Camera or baseline changes trigger an update, including for tilted cameras, multiple cameras, and dynamic model patches. External scenes specify baseline classes with `baseline_classes`. Scenes without those classes use absolute quantization.

Optical flow uses a fixed pixel quantization step. Zero motion and floating-point noise that quantizes to zero require no sparse entries. NaNs, `flow_valid`, and `flow_visible` are preserved separately. `storage.numeric_export.depth_encoding: runs` uses runs of depth baseline residuals, and `flow_encoding: runs` uses runs shared by the flow channels at each pixel. These defaults use the baseline and sparse encodings and compress each array once. Choose `dense`, `coo`, or `runs` explicitly. The encoder uses the chosen representation for every frame, and the smallest format can vary by scene. Quantization precision stays the same across representations. The archive uses byte shuffling and zlib with CRC32 corruption detection. If an array contains infinity or exceeds the safe integer range, the encoder stores the entire array as lossless floating point. Online collection, metadata-only reconstruction, and compact export store and follow the same encoding settings. Legacy records with missing encoding fields use the current defaults, and saved fields take precedence. The decoder reads the packet header.

RGB defaults to uniform 6-bit quantization per channel, giving 64 levels at the original spatial resolution. Encoding uses `q = round(x × 63 / 255)` and decoding uses `x' = round(q × 255 / 63)`. The decoded result is uint8 RGB with a maximum error of 2 per channel on the 0–255 scale, matching the `quant6` preview. The quantization can produce banding on tabletop gradients and preserves sharp edges without JPEG-style artifacts. The encoder compresses the codes with zlib. Set `rgb_bits` from 1 to 8, with 8 for lossless RGB.

Depth defaults to a 0.0001 m step (100 µm), with about 50 µm maximum error for finite values plus rounding in the output dtype. Optical flow defaults to a 1/64 px step with about 1/128 px maximum error per channel. Semantic and instance labels, forces, masks, `state`, `qacc`, `qacc_warmstart`, `bodies`, and `contacts` are lossless. Online and offline writes apply the same quantization. NPY export saves the values that are read or reconstructed, including the effects of any quantization already applied. Use the numerical arrays as the source of truth for analysis. This override sets the storage precision explicitly.

```yaml
storage:
  numeric_export:
    format: compact
    rgb_bits: 6  # Use 8 for lossless RGB.
    depth_step_m: 0.0001
    flow_step_px: 0.015625
    baseline_classes: [table, walls]
    compression_level: 6
```

Export defaults to the episode's stored settings. Explicit `export --config <file.yaml>` and `--array-format` overrides take precedence. For an older episode without a `numeric_export` section, the current defaults fill that section. If the section exists but lacks `rgb_bits`, only the bit depth is filled. The decoder uses the precision stored in the archive. `arrays.h5` includes the selected modalities, masks, baselines, label tables, camera calibration, frame events, and lossless physics arrays. Its numerical data can be read directly without the original episode assets or a renderer.

New episodes use `schema_version=2` and `array_archive_version=3` across bit depths and sources. Each RGB packet stores its own bit depth and decoding rule, so a change in defaults leaves existing files interpretable. The writer atomically publishes the partial file after closing it and refuses to overwrite existing archives. `manifest.numeric_export` records the actual settings, path, raw array bytes, total file size, and compression ratio. The file size includes embedded model assets for new archives. The ratio is relative to the raw numerical arrays and excludes video and PNG. It varies with scene complexity, the proportion of moving pixels, and the frame count.

[Numerical export commands](../usage/export.md) · [Numerical export contract (Chinese)](../architecture/export-format.md#紧凑数值导出契约)

## Read a numerical archive

```python
from data import ArrayArchiveReader

with ArrayArchiveReader('output/compact/episode-name/arrays.h5') as reader:
    frame_id = reader.indices[0]  # Source frame index. Selections can be non-contiguous.
    depth = reader.array(frame_id, 'overhead/depth')  # float32, in meters
    flow = reader.array(frame_id, 'overhead/flow')    # float32[..., 2], in pixels
    valid = reader.array(frame_id, 'overhead/flow_valid')
    qacc = reader.physics(frame_id, 'qacc')          # lossless
    metadata = reader.metadata(frame_id)
```

## Push T optical flow

Optical flow uses rigid-surface projection with depth, geometry poses, and camera calibration from consecutive original frames. It accounts for translation, rotation, and camera motion. The decoded array is float32 H×W×2, with `du` positive to the right and `dv` positive down, in pixels per original recording interval. Selecting frames `0,30,60` still gives the pairs `0→1`, `30→31`, and `60→61`. `flow_valid` marks points with computable geometric displacement, including points that are occluded or leave the image. `flow_visible` indicates next-frame visibility, approximated on the raster by geometry ID and depth agreement. The final frame has no successor, so its displacement is NaN and both masks are false. Geometry-size changes and unsupported nonrigid surfaces produce no valid correspondence. The manifest and frame metadata store frame pairs and actual `dt_s`. NPY mode writes `flow.npy`, `flow_valid.npy`, and `flow_visible.npy`.
