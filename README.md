# ByteDrive JEPAGenie

[简体中文](README.zh-CN.md)

ByteDrive JEPAGenie uses MuJoCo 4.0 to collect and reconstruct multimodal robot interaction data. The v3 world model and its training, validation, and sampling pipelines support Push T in cluttered environments. The separate 3DWS pipeline draws on the multimodal 3D simulation ideas of 3D World Simulator to collect, reconstruct, and export trajectories for future bimanual model development. [3D World Simulator](https://jwang771.github.io/3dworldsimulator/)

## 3DWS demo

[![3D World Simulation demo cover showing an ALOHA 2 workbench as a point cloud](Doc/media/3dws-promo-cover.jpg)](Doc/media/3dws-promo.mp4?raw=true)

[Watch or download the demo (1080p MP4)](Doc/media/3dws-promo.mp4?raw=true)

The video shows the six bimanual tasks, multimodal sensing, and the Godot, MuJoCo OpenGL, and Blender EEVEE rendering backends. The model diagrams reflect the design at the time of production. [Current model architecture and interfaces](Doc/模型与训练.md)

## Setup

Run these commands from the repository root in PowerShell. The lockfile pins MuJoCo to 4.0.0.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## 3DWS bimanual data collection

`collect-3d` uses ALOHA 2 for six tasks from Appendix C of the 3D World Simulator paper. The tasks are assembly, cloth folding, Push T, box closing, rope threading, and pen insertion. Episodes can record multiview RGB-D, continuous actions for both arms, fingertip contact forces, and workspace point clouds. Use `collect` for the standalone cluttered Push T environment. [3D World Simulator](https://jwang771.github.io/3dworldsimulator/)

**Cloth-folding episode.** Five RGB-D views, a colored point cloud, and a fingertip contact-force panel.

<img src="Doc/media/3dws-cloth-multimodal.png" alt="Cloth-folding preview with overhead, front, and wrist RGB-D views, a point cloud, and fingertip force maps" width="480">

**Voxel occupancy.** A single cloth-folding point cloud voxelized on a 48 × 48 × 24 grid, with projections along all three axes.

![Voxel occupancy and orthographic projections of a cloth-folding scene](Doc/media/3dws-cloth-voxel-occupancy.png)

```powershell
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git output/3dws-menagerie
git -C output/3dws-menagerie checkout eea4c7431b63da8278b0ff31638e0b0e941cec0e
git -C output/3dws-menagerie sparse-checkout set aloha
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks assembly,cloth --workers 2
```

Set `world3d.robot_assets` if you already have the ALOHA 2 model directory. The collection command uses Godot by default. Set `world3d.godot_executable` to your installation or append `--rgb-backend opengl` to use MuJoCo OpenGL for RGB. Use `--config` to override the `world3d` defaults. This example collects random cloth-folding episodes and configures two cameras independently. [Default configuration](config/default.yaml)

```yaml
world3d:
  tasks: [cloth]
  quotas: {expert: 0, expert_mixed: 0, random: 3}
  workspace: {lower: [-0.29, -0.27, -0.03], upper: [0.29, 0.27, 0.28]}
  point_cloud: {mode: depth, cameras: [overhead, wrist_left], depth_every: 5}
  limits:
    cloth: {duration_s: 4.0, quotas: {random: 5}}
  cameras:
    overhead: {width: 320, height: 240, near: 0.015, far: 2.0, every: 2}
    wrist_left: {width: 160, height: 120, every: 5, modalities: [rgb, depth]}
```

The default setup records five 848×480 RGB-D streams at 10 Hz from overhead, two front cameras, and two wrist cameras. Godot renders RGB and MuJoCo OpenGL renders depth. Each camera has independent settings for resolution, capture interval, `mount`, position, orientation, and modalities. You can add cameras by name or set `modalities: []` to disable image archiving for a camera. Fixed cameras frame the workspace automatically. Set `fit_workspace: false` to use manual `lookat` and `fovy` values. Use `clip_workspace` to control cropping per camera. [Camera layout](https://jwang771.github.io/3dworldsimulator/#how-it-works) · [Dataset specifications](https://github.com/jwang771/3d-world-simulator/blob/main/docs/data.md#datasets)

`world3d.workspace.lower/upper` defines the world-space XYZ bounds in meters for all six tasks. The defaults are symmetric along X and Y. Override either boundary per task with `world3d.limits.<task>.lower/upper`. The effective bounds govern end-effector motion, automatic framing for fixed cameras, and point-cloud cropping.

The default `world3d.point_cloud.mode: depth` back-projects synchronized RGB-D from selected cameras at the `depth_every` interval. With `cameras: []` it uses all cameras enabled for image capture. You can also explicitly select cameras dedicated to the point cloud. In `geometry` mode, the collector samples surfaces directly on every frame and uses only the top surface of the tabletop. Set the mode to `off` to disable point clouds. Both sampling modes use `world3d.point_spacing_m` and `world3d.max_points`, which default to 2.5 mm and 24,576 points. Adjust camera fill lighting with `world3d.light_intensity` and `world3d.light_fill`.

The collector writes run results and the total number of saved frames to `summary.json`. Use `src.cli inspect` to inspect an episode and `src.cli reconstruct` with `--modalities robot` to save actions, state, and contact forces to a new file. Include `point_cloud` for episodes that recorded it. [Architecture and data contract (Chinese)](Doc/架构与数据契约.md)

3DWS collection uses `storage.write_mode: episode`. Frames with no depth baseline dependency are encoded during collection and held in memory. `storage.encoding_workers` controls encoding concurrency. At the end of the episode, the collector builds and writes the HDF5 file and atomically publishes it after closing it. The episode embeds the scene assets.

```powershell
$world3dEpisode = 'path/to/episode.h5'
.\.venv\Scripts\python.exe -B -m src.cli export $world3dEpisode --output output/world3d-preview --preview-only
```

The combined video shows recorded camera views, the colored point cloud, dense contact-force maps for the four inner finger pads, and frame timestamps. Use `--modalities robot/finger_contact_field --video-mode separate` to export Fn, Fu, and Fv separately. `export.finger_contact_scale_n` sets the full-scale display value in newtons per cell. Select `--modalities point_cloud` for the point cloud alone, or `--video-mode both` to save separate views alongside the combined video. Standalone point-cloud views default to 512×512, configurable with `export.point_cloud_view_size`. Lower-frequency camera and depth-derived point-cloud views reuse the most recent sample and display its source frame index.

The default cloth material has a weave texture that deforms with the mesh, and the default scene uses the existing OpenGL lighting. Godot, MuJoCo OpenGL, and Blender support collection, reconstruction, and export for all six tasks. The default Godot executable path is `D:/APP/Godot/Godot_v4.7.1-stable_mono_win64_console.exe`. Set `world3d.godot_executable` to point to your installation. Godot renders the shared MuJoCo state, including cloth and rope. The runtime source and shaders ship with the project. `output` holds verification data and generated results. [Rendering pipeline (Chinese)](Doc/渲染管线.md)

```powershell
# Godot is the default for collection. You can also select opengl or blender.
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks pusht --rgb-backend godot
# Reconstruction and export reuse recorded RGB by default. An explicit backend renders the original exposure frames.
.\.venv\Scripts\python.exe -B -m src.cli reconstruct $world3dEpisode --rgb-backend godot --output output/godot-derived.h5
.\.venv\Scripts\python.exe -B -m src.cli export $world3dEpisode --rgb-backend godot --output output/godot-export --array-format both
```

All three commands share geometry, camera calibration, crop masks, and depth point-cloud color sampling. Changing the RGB backend preserves physics, depth, labels, and point-cloud coordinates. Reconstruction and export accept `opengl`, `blender`, and `recorded` in addition to `godot`.

To select Blender EEVEE for collection and offline export, save the following settings as `blender.yaml`. The installation directory can be absolute or relative to the repository root. The documented rendering checks used Blender 5.2.1 LTS.

```yaml
world3d:
  blender_dir: 'D:/APP/Blender'
  rgb_backend: blender
  blender_gpu_backend: vulkan
export:
  world3d_rgb_backend: blender
```

```powershell
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config blender.yaml
.\.venv\Scripts\python.exe -B -m src.cli export $world3dEpisode --config blender.yaml --output output/blender-export --array-format both
```

Blender renders RGB from the same-frame MuJoCo state and camera calibration. MuJoCo supplies depth, validity masks, and segmentation. Offline export uses the original exposure frames and compact encoding and recolors depth-fused point clouds at their original sample coordinates. Use `--frames` to preview a subset. When rerendering 4.0.0 recordings offline with 4.0.1, the pipeline recompiles the archived scene and checks the state layout, camera calibration, and point-cloud sample positions.

`world3d.blender_gpu_backend` defaults to `auto` and also accepts `opengl` or `vulkan` for collection and offline rendering. The episode header and export manifest record the Blender graphics backend and device used.

Set episode counts and `expert_seconds`, `expert_mixed_seconds`, or `expert_random_seconds` in `world3d.quotas`. Override quotas per task under `world3d.limits.<task>.quotas`. Duration is the sum of the simulation time between the first and last archived frames of each episode. The collector skips a policy group when both quotas are zero.

An episode ends when its task succeeds in any of the four policy groups. The pure expert group counts only successful trajectories, and `retries` and `failure_limit` apply only to that group. Mixed expert, pure random, and expert plus random groups archive valid trajectories from successful, timed-out, and early-aborted episodes. With episode-count quotas, the collector attempts each slot once. With duration quotas, collection continues until it reaches the target, or stops if an attempt adds zero duration after the planned episode count is exhausted. If an episode aborts before settling and has no recorded frames, the run report records the cause and outstanding quota.

The cloth preset archives raw physics state, colored point clouds, actions for both arms, end-effector state, and finger-pad contact forces. Each episode lasts up to 30 simulated seconds. Physics steps at 450 Hz, state and `robot/` arrays are recorded at 50 Hz, and point clouds are sampled at 10 Hz. Five cameras temporarily render Godot RGB and MuJoCo depth for point-cloud color and coordinates. The target total is 3 simulated hours, with 45 minutes of successful expert trajectories, 2 hours of archived mixed expert trajectories, and 15 minutes of archived expert plus random trajectories. The preset and output path retain their historical names. Output goes to `datasets_output/world3d-cloth-6h`. [Cloth collection preset](config/world3d-cloth-4h.yaml)

```powershell
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-cloth-4h.yaml
```

`world3d.initial_randomization` specifies per-task initial translation and yaw ranges as half-widths, along with prop colors and the height of the rope arch. `world3d.cloth` controls cloth dimensions, initial wrinkles, mesh, and solver accuracy. The flat size defaults to 24×17 cm and can be set with `size_m`. The expert first attempts to spread the cloth and align it with the table axes, then folds it. `randomization.initial_state` records the sampled values. `robot/cartesian_action` stores per-frame actions for both arms, and `event.action_valid` flags executable actions, excluding the terminal record.

All six tasks move objects through joint actuation, collisions, and friction. `event.contact_grasps` records a grasp when both inner pads exert sufficient normal load on the same task object. The expert retries missed or lost grasps within the stage time limit. New episodes use `description.task.grasp_model=contact`, and historical episodes retain the recorded model and trajectory.

End-effector orientation commands support pitch, yaw, and roll about the tool's forward axis. Random segments sample roll independently for each arm. `world3d.max_rotation_rad_s` limits the combined angular speed, and `world3d.max_joint_target_speed_rad_s` limits the rate of change of joint position targets. For box closing, spherical tips on both end effectors support and push the lid based on the measured hinge angle.

Mixed expert collection draws one failure from `world3d.failure_templates.<task>` per episode. Use a single-entry list such as `box: [lost_lid_support]` to target a specific failure. Once the physics criteria confirm it, the collector records the failure frame and type and applies a segment of random perturbation before resuming. Failure activation and successful recovery are recorded separately. The default sampling pool contains 36 templates across the six tasks, including cloth-edge slip, incomplete spreading, and misaligned fold edges. [Failure templates and criteria (Chinese)](Doc/架构与数据契约.md)

`expert_random` interleaves full random policy segments, including random gripper commands, with expert operation. One expert segment runs before the first random segment. After each subsequent expert segment, `expert_random_probability` (default 0.25) determines whether to insert another. Random segments last `random_preference_frames` frames (default 20). The expert replans from the live state after each random segment. Episodes that end before the first random segment are also archived, with `random_frames` set to zero.

Enable this group with `world3d.quotas.expert_random` or `expert_random_seconds`. Both default to zero. This override collects three expert plus random episodes and can be used with `--tasks`.

```yaml
world3d:
  quotas: {expert: 0, expert_mixed: 0, random: 0, expert_random: 3}
```

## Push T in cluttered environments

### Collection and reconstruction

To inspect, reconstruct, or export an existing Push T episode, use the same MuJoCo version as the collector.

**Push T episode.** Overhead RGB, depth, semantic segmentation, optical flow, and contact-force maps.

![Multimodal preview of the T-shaped block and clutter on the table](Doc/media/push-t-multimodal.png)

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --mode feedback
.\.venv\Scripts\python.exe -m src.cli collect --mode random --metadata-only --seed 42 --episodes 5
```

The default output directory is `output/datasets/`, with one compact HDF5 file per episode. New episodes embed scene assets, so a single file can be moved, read, and rerendered. The shared `assets/<sha256>.zip` generated at initialization can still be reused. Keep the external assets directory alongside legacy schema 1 episodes.

Push T defaults to `storage.write_mode: episode`. The collector copies raw arrays and events into memory. At episode end it batch-encodes them, builds an in-memory HDF5 image, writes a partial file in one application-level write, and atomically publishes it after closing it. The operating system may split the write into multiple disk requests. The shared scene asset ZIP is saved once at initialization. Compact export also accumulates the selected frames for `arrays.h5`, reuses matching payloads, and encodes and writes the remaining arrays at the end.

`storage.encoding_workers: 4` controls parallel array encoding at episode end. Set it to 1 for serial encoding. A single writer per episode performs all HDF5 operations in order. For multi-episode collection, `storage.overlap_episodes: true` overlaps encoding and writing the previous episode with physics and rendering for the next. At most one episode runs in the background. OpenGL stays on the main thread, and the collection command waits for all files to publish and propagates background errors. Single-episode and stream collection are synchronous. Set the flag to false to disable overlap. Depth and segmentation share one draw and readback, reducing full-modality rendering from three passes to two. Optical flow reuses unquantized geometry and matching static projections and checks occlusions on every frame. Collection, reconstruction, and export share these implementations. [Reconstruction and export benchmarks (Chinese)](Doc/重建与导出性能.md)

Size the memory budget using uncompressed arrays. One 512×512 camera recording all modalities including optical flow for 20 seconds at 30 Hz needs about 4.4 GiB of modality buffers, plus physics, events, and temporary memory for the compressed HDF5 image. The default camera is 256×256. With overlap enabled, up to two episodes' raw buffers can be resident at once. Disable overlap if memory is limited. `write_mode: stream` appends frames incrementally in the same compact format. `flush_every` applies only in stream mode. On a catchable error, the episode writer attempts to save complete accumulated frames as an unfinished partial file. A forced termination or power loss leaves the in-memory episode with no recoverable prefix on disk.

Online collection, filling in metadata-only episodes, reconstruction, and compact export all use `ArrayArchiveWriter`.

| Item | Contract for new episode files |
| --- | --- |
| Format | `schema_version=2`, `array_archive_version=3`. Arrays, physics, and metadata are indexed by source frame, with shared baselines. |
| RGB, depth, and optical flow | 6-bit RGB, baseline depth residuals, and quantized sparse optical flow. |
| Labels, force maps, and physics | Lossless storage with the original dtypes, shapes, and units. |
| Scene assets | The archive embeds the complete model for standalone state restoration and rerendering. |
| Readers | `EpisodeReader` and `FrameResolver` for scenes, `ArrayArchiveReader` for direct numerical access. Both interfaces support online and offline results. |

Metadata-only collection uses the same structure and leaves modality arrays empty until they are generated. Given the same scene state and precision, online and offline results have identical decoded modality values and encoded payloads. Total file size can vary with provenance, sampling settings, timing statistics, and cache identity attributes. Existing modalities are reused first, so repeated export at the same precision does not accumulate quantization error. Legacy lossless episodes, standalone numerical archives in versions 1 and 2, and older derived caches remain readable. Reconstruction and export can create a new unified archive while leaving source files intact.

By default, collection runs for `simulation.duration_s`. Reaching a goal records an event and switches to a new goal. In `scene.sampling.mode: table`, the T's center of mass is sampled over its full feasible placement area, based on its rotated footprint and a 1.5 cm margin. The goal is drawn independently from positions at least 12 cm from the current T, where the T fits at the same orientation and the marker stays within bounds. The path to the goal may contain obstacles. At a T orientation of 0°, the approximate default sampling ranges for the center of mass and goal are X [−0.335, 0.335] m and Y [−0.282, 0.388] m. The ranges follow the footprint at other orientations. The pusher has a 70% chance of first trying a placement near the T. Otherwise, the collector samples across the table. It checks all candidates for initial overlap and table boundaries.

The default `feedback` policy mixes in random exploration with a 25% probability per action segment. Segments last 0.2–0.6 seconds. The random policy also holds actions briefly to avoid small displacements caused by changing direction every frame. The built-in table scene switches goals every 4 seconds, on confirmed success, or after a prolonged stall. Recording continues until the time limit. A switch moves the non-colliding marker and preserves the physical state of the objects. Per-frame `metadata.event` stores the active goal, its index, the reason for the switch, and metrics for the previous goal. Reconstruction restores the marker from the saved model patch.

With `controller.push_mode: feedback`, A* first routes the pusher to the side opposite the goal. The policy then chooses WASD actions from the goal direction and lateral error without running physics rollouts. `push_alignment_m: 0.02` sets the lateral correction scale. Segment-based exploration, goal switching, and the physics frequency use their own settings. Select `push_mode: predictive` for the original rollout policy. You can reduce its `prediction_frames: 5` setting explicitly. Rollouts reuse workspace memory and copy the full current state for each candidate. The policies produce different trajectories. Historical episodes reconstruct from saved state, and records without `push_mode` retain the `predictive` policy identity.

Compact numerical export with video disabled skips display image generation. When settings match, export validates and reuses modality, physics, and baseline payloads directly, before decoding anything or initializing a simulator. The automatic depth display range reads only the first depth frame, mask, and referenced baseline for each camera. A fixed range skips those reads. New modalities are quantized once. Changing an encoding representation at the same precision works directly with the integer codes. Frame reading and baseline preparation avoid redundant restoration, physics fields load on demand, and optical-flow backfilling looks up frames directly by source index. Output uses `schema_version=2` and `array_archive_version=3` with the original dtypes, units, and precision.

Encoding workers group array jobs by frame and prefetch up to `2 × storage.encoding_workers` frames. One thread writes each HDF5 file. `storage.episode_workers` and `export.episode_workers` control the number of independent episode processes and default to 1. Use `--workers 2` for two processes in collection or directory export. This creates no additional caches or copies. For collection, multiprocessing replaces cross-episode overlap. Each process owns one episode buffer and its own model, GL context, and HDF5 file. On Windows, call this functionality from external Python under `if __name__ == '__main__':`. The CLI already provides this guard.

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --episodes 4 --workers 2
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/parallel-export --no-video --workers 2
```

Set `simulation.end_on_success: true` to end an episode on success, `controller.exploration_probability: 0` for pure feedback, or `controller.action_hold_s: [0,0]` for a new random action on each frame. Set `controller.goal_resample_s: 0` to disable periodic switching. Continuous collection still switches on success or stalls. `scene.sampling.mode: legacy` uses `initial_jitter` and `initial_distance` for the original short paths near the center. Table mode samples from the full feasible area. Historical episodes reconstruct from the saved model, configuration, and patches.

Goal switches are recorded as external scene events and can serve as context for world-model training. Collection results include `goals_reached`, `goal_changes`, and `clutter_contact_frames`, the last counting frames with positive normal contact forces between clutter and the T or pusher. Fixed-duration episodes report `duration` on normal completion. Single-goal episodes report `success` or `timeout`. External scene factories define their own goals and switching logic.

```powershell
$episode = (Get-ChildItem output\datasets\*.h5 | Where-Object Name -notlike '*.derived-*' | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
.\.venv\Scripts\python.exe -m src.cli inspect $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only
.\.venv\Scripts\python.exe -m src.cli export $episode --frames 0,30,60 --no-video --output output/numeric-example
```

`export` generates a compact numerical `arrays.h5` archive, a combined video, and a manifest by default. `--preview-only` writes the video and manifest, with three preview images in combined mode. When you select nonconsecutive frames, videos follow the same selection order. The manifest records the original frame indices and timestamps, and the combined video displays the time.

### Model and training

The trainer reads compact HDF5 archives that follow the cluttered Push T contract (`schema_version=2`, `array_archive_version=3`). It accepts collected episodes and compact `arrays.h5` exports with contiguous source frames, forward optical-flow pairs, and each selected camera's RGB, depth, flow and masks, semantic and instance segmentation, and force maps for the tabletop and rigid block. Offline statistics scan `output/datasets` by default. Set `training.data` to point to another directory with matching archives. NPY and PNG exports are available for external tools.

The v3 model uses a Full/Low backbone, BlockAttnRes, AdaFuse, read-only content CLS tokens, registers, MeanFlow, and global VISReg. Tabletop and block forces are encoded and standardized separately using offline statistics. V3 uses lightweight within-patch convolutions, action-conditioned AdaLN, temporal RoPE, and read-only conditioning K/V. It embeds denoising time with MeanFlow angular frequencies and two separate MLPs. The loss uses stop-gradient adaptive weights and reports stability metrics. The default input encoder has about 2.44M parameters, and the full model has about 31.37M. V1 and v2 checkpoints require retraining. Compatible recordings, normalization statistics, and projection tables can be reused.

Install the optional training dependencies in the project environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

The training guide covers configuration, statistics, training, checkpoint resumption, and sampling. [Model and training (Chinese)](Doc/模型与训练.md)

Once `output/datasets` contains compatible recordings, compute normalization statistics and run training with the default configuration. The last command validates the resulting checkpoint.

```powershell
.\.venv\Scripts\python.exe -m src.cli stats
.\.venv\Scripts\python.exe -m src.cli train
.\.venv\Scripts\python.exe -m src.cli validate output/training/run/last.pt
```

The default training window is 2 seconds with a 1-second stride, yielding windows at 0–2, 1–3, and 2–4 seconds. At 30 Hz, each window has 60 frames in 20 three-frame blocks. The trainer splits training and validation by source episode first. The loader drops incompletely labeled blocks at the end of the source episode and trailing windows shorter than 2 seconds. If you change the window or stride, start training in a new output directory and reuse the existing normalization statistics.

In the default 100-epoch run, epochs 97–100 use FP32, and epochs 99–100 train only the MeanFlow prediction head. At both phase transitions, CUDA probes forward and backward memory on the longest real window. It adjusts batch size and gradient accumulation to keep `batch size × accumulation steps × GPU count` constant. The CPU always uses FP32 and the configured batch size. [Precision annealing, frozen parameters, and resumption (Chinese)](Doc/模型与训练.md#精度退火与预测头微调)

## Compact numerical export

```powershell
# Export compressed depth, flow, masks, and lossless physics from an episode or dataset directory.
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/compact --no-video --modalities depth,flow

# Export per-frame NPY/PNG. Choose both to write both formats for comparison.
.\.venv\Scripts\python.exe -m src.cli export $episode --output output/npy --array-format npy --no-video
```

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

New episodes use `schema_version=2` and `array_archive_version=3` across bit depths and sources. Each RGB packet stores its own bit depth and decoding rule, so a change in defaults leaves existing files interpretable. The writer atomically publishes the partial file after closing it and refuses to overwrite existing archives. `manifest.numeric_export` records the actual settings, path, raw array bytes, total file size, and compression ratio. The file size includes embedded model assets for new archives. The ratio is relative to the raw numerical arrays and excludes video and PNG. It varies with scene complexity, the proportion of moving pixels, and the frame count.

## Visualization and per-modality videos

The combined layout places RGB and depth on top, with semantic segmentation, optical flow, tabletop force, and the four side-force views below at half width. The default layout shows optical flow and retains the underlying instance labels. Choose `--instance-view instance` for the instance view or `--instance-view both` for both. Titles are placed outside the main views, and the views preserve camera position, field of view, framing, and original frames. `export.layout.main_width` sets the main panel width and defaults to 256.

```powershell
# Write a separate video for each modality. Use the original episode path from above.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --output output/exports/separate

# Render only the requested camera modalities.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --modalities rgb,depth,seg_semantic,flow --output output/exports/cameras

# Generate the combined video and separate videos in one export.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode both --output output/exports/both

# Show instance segmentation. Select both to include optical flow as well.
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --instance-view instance --output output/exports/instances
```

Pass a dataset directory as input to export episodes in a batch and use `--output` to specify the destination.

```powershell
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/exports/batch --preview-only --video-mode separate
```

The batch exporter searches recursively for source `.h5` and `.hdf5` episodes. It preserves relative subdirectories and names each output directory after the source file stem. For example, `datasets/episode_a.h5` writes to `batch/episode_a/` and `datasets/group_b/episode_a.h5` writes to `batch/group_b/episode_a/`. Each episode directory has its own `manifest.json` and `videos/`. If the destination is inside the dataset, the scan excludes the output subtree.

Batch mode accepts `--config`, `--frames`, `--modalities`, `--no-video`, and all three video modes. Frame selection applies independently to each episode, with negative indices relative to that episode's end. Each episode uses its own saved data settings. Display settings come from the current defaults, with explicit overrides applied last. Matching derived caches in the episode directory are reused automatically. The input scan skips derived caches, including renamed ones, incomplete recordings, and unrelated HDF5 files. `--derived` is available only for single-episode export.

The terminal reports per-episode progress. `batch_manifest.json` at the output root records source-to-destination mappings, success counts, skip reasons, and failure details. Corrupt input, missing assets, out-of-range frames, or output conflicts are reported per episode and processing continues. If any episode fails, the CLI returns a nonzero exit code. Use a new destination for revised settings because the exporter protects existing episode outputs. Rerunning updates only the batch manifest for outputs that already exist. An empty input scan or a conflicting output mapping fails before export starts.

The default standalone camera videos are `videos/overhead/rgb.mp4`, `depth.mp4`, `seg_semantic.mp4`, and `flow.mp4`, at the original resolution and without overlays. Enabling the instance view adds `seg_instance.mp4`. Force surfaces have separate `videos/force/<surface>/fn.mp4`, `fu.mp4`, and `fv.mp4` files, each at the resolution of its force map. The default scene yields 19 separate videos. `--video-mode both` adds one combined video. All videos use the same frame count and order. With an explicit `--modalities` list, `seg_instance` selects instance segmentation and `flow` selects optical flow. `seg` is an alias for both segmentation modalities.

Optical flow uses rigid-surface projection with depth, geometry poses, and camera calibration from consecutive original frames. It accounts for translation, rotation, and camera motion. The decoded array is float32 H×W×2, with `du` positive to the right and `dv` positive down, in pixels per original recording interval. Selecting frames `0,30,60` still gives the pairs `0→1`, `30→31`, and `60→61`. `flow_valid` marks points with computable geometric displacement, including points that are occluded or leave the image. `flow_visible` indicates next-frame visibility, approximated on the raster by geometry ID and depth agreement. The final frame has no successor, so its displacement is NaN and both masks are false. Geometry-size changes and unsupported nonrigid surfaces produce no valid correspondence. The manifest and frame metadata store frame pairs and actual `dt_s`. NPY mode writes `flow.npy`, `flow_valid.npy`, and `flow_visible.npy`.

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

Export settings come from three sources.

| Settings | Default source or priority |
| --- | --- |
| `export.*` settings for palettes, colors, display ranges, layouts, destinations, video encoding, and playback | Current `config/default.yaml` |
| Collection, data processing, and storage settings such as `simulation`, `scene`, `cameras`, `modalities`, `force`, and `storage` | Configuration saved in the episode |
| Explicit `--config`, CLI options, or Python API `cfg` | Applied last, at highest priority |

To apply new display settings, export to a new directory using the existing recordings and reconstruction caches. Existing output directories are protected. Playback FPS comes from the current display settings. Source timestamps come from the archived frames.

Relative paths resolve from the repository root. Absolute paths are also supported.

## Configuration and randomization

Use `--config config/my_run.yaml` to recursively override defaults. Keep run parameters in YAML so they can be applied without changing Python code. [Default configuration](config/default.yaml)

```yaml
simulation:
  seed: 100
  episodes: 10
scene:
  clutter:
    enabled: true
    sphere_count: 6
    box_count: 6
    sphere_radius: [0.025, 0.040]
    box_size: [0.050, 0.080]
    placement: interactive
    path_fraction: 0.4
    path_band: 0.12
randomization:
  friction_ranges:
    table_t: [0.25, 0.45]
    table_pusher: [0.15, 0.30]
    pusher_t: [0.40, 0.70]
  colors_hsv:
    t: {h: [0.50, 0.65], s: [0.60, 0.85], v: [0.70, 0.95]}
modalities:
  rgb: {enabled: false}
  depth: {enabled: true, every: 2}
  flow: {enabled: true, every: 1}
  seg: {enabled: true, every: 1, semantic: true, instance: true}
  cube_force: {resolution: [64, 64]}
  table_force: {resolution: [256, 256]}
```

Friction values are MuJoCo sliding friction coefficients. Explicit contact pairs sample independently for tabletop–T, tabletop–pusher, pusher–T, and wall–object. The two boxes forming the T share their sampled values. Object groups sample colors from HSV ranges. The collector samples once per episode and records the seed, ranges, sampled values, and complete model. With randomization disabled, it uses the range midpoints. Scene sampling, actions, and subsequent goals use independent random streams, so changing modalities preserves trajectories for the same seed.

The default clutter has six rolling spheres of radius 2.5–4 cm and six free rigid boxes with side lengths of 5–8 cm. `interactive` placement checks initial footprints, table boundaries, and clearance between clutter objects. About 40% of objects first attempt placement within 12 cm of the line from the T to the initial goal. The rest are sampled across the tabletop. Repeated near-path failures caused by overlaps or crowding fall back to whole-table candidates. Exhausting all attempts raises an error. `randomization.clutter[].placement_region` records the actual candidate region. `placement: clear` protects the entire task corridor, and `enabled: false` removes clutter. Both preserve the initial base-task sample for the same seed. Feedback approach routes around clutter. Pushing and random exploration can make physical contact, so collision counts may vary between episodes.

Semantic maps use `<camera>/seg_class`, and instance maps use `<camera>/seg_instance`. Both store lossless int32 labels. The semantic mapping is background=0, table=1, walls=2, target=3, t=4, pusher=5, sphere=6, and box=7. Clutter of the same class shares a semantic ID, and each registered entity has a separate instance ID. The `semantic` and `instance` booleans above control recording independently. The default combined video displays semantic segmentation and optical flow and can also display instances. Export manifests include the entities, classes, and label colors.

Use either segmentation modality on its own, or use `seg` to select both. The stored semantic path remains `seg_class`.

```powershell
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_semantic
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_instance
```

The built-in goal marker is a solid disc close to the tabletop. `scene.target_radius` defaults to 2.5 cm and `scene.target_height` to 1 mm. Its color is randomized, collisions are disabled, and both its semantic and instance IDs are 3. New episodes use the disc. Existing episodes restore the marker from their saved assets.

To keep the goal as conditioning metadata, set `scene.hide_target` to true. It defaults to false.

```yaml
scene:
  hide_target: true
```

This setting hides the marker in online collection, metadata-only reconstruction, and single-episode or batch export, including compact archives, NPY/PNG, and combined or separate videos. RGB, depth, both segmentation maps, geometric flow, and depth baselines then show the scene behind the marker. Goal coordinates, goal-switch events, entities, and model properties are still stored as metadata. Physics, control, and goal detection are unchanged. External `RecordSession` instances add `event.goal` when the task includes a goal. External goal markers are detected from a registered entity with `class_name=target`, `role=target`, or a body named `target`. Unregistered child bodies inherit their entity.

Reconstruction and export read the archived `hide_target` setting. For older episodes without it, the default is false. Change the current default for future collection. To apply the same setting to an existing episode, pass an explicit override such as `hide-target.yaml`.

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli export $episode --config hide-target.yaml --output output/exports/hidden-target
# Batch export accepts the same override.
.\.venv\Scripts\python.exe -m src.cli export output/datasets --config hide-target.yaml --output output/exports/hidden-dataset
```

Changing this setting invalidates saved or cached images and optical flow for the changed scene. The pipeline regenerates the affected modalities and writes a new result while keeping the source file read-only. The export manifest records the applied value in `hide_target`. Override it with false to show the marker again.

## Required records and reconstruction

Even with all optional modalities disabled, every output frame stores the full integration state, `qacc`, `qacc_warmstart`, entity motion, raw contact positions, forces and torques, and changes to model properties. The simulation and output rates follow the configuration. Only output frames are stored.

Reconstruction restores each output frame directly from the recorded state. It reuses saved images and force maps and computes any missing modalities. Accelerations and raw contact forces are read from the archive. Exact consistency checks apply to the same MuJoCo version and local rendering backend. Pixel values can vary across GPUs and drivers, and only sampled states are restored.

Dense force maps are **estimates weighted by penetration and constrained by solver resultants**. Each cell stores the normal force and two tangential components, in newtons, distributed over the contact area. The cell values represent the load distribution implied by the solver and geometry. [Architecture and data contract (Chinese)](Doc/架构与数据契约.md)

By default, `reconstruct` writes `<episode-stem>.derived-<settings-hash>.h5` next to the source. A subsequent `export` on the original episode with `--preview-only` automatically reuses matching frames and modalities. Reconstruction with identical settings returns the existing complete result. If only some frames were reconstructed, the rest are computed as needed. Changing the source file, camera settings, or force parameters invalidates the corresponding cache.

For a custom reconstruction output path, pass it to `export` with `--derived` to reuse the result. A reconstructed archive in the unified format can also serve directly as episode input. Legacy derived caches that contain only modalities require the original scene archive. Export and reconstruction keep source files read-only. Frame subsets preserve the original indices and cumulative model patches, and both reader interfaces support them. If the next source frame and its corresponding optical flow are missing, forward flow for that pair is unavailable.

The classic renderer uses OpenGL, the force-field estimator uses NumPy on the CPU, and video encoding uses CPU libx264. Use `--preview-only` when you need only a preview. Full export also writes the compact numerical archive, and NPY compatibility mode writes NPY and PNG files. [Reconstruction and export benchmarks (Chinese)](Doc/重建与导出性能.md)

## Integration with external Python programs

A scene factory returns `src.scene.SceneSpec`. A controller factory returns an object with `choose(model, data, task)`. Configure a factory as `module:factory`. A standalone Python program can also use `src.recording.RecordSession` to submit frames directly.

```powershell
.\.venv\Scripts\python.exe -m scripts.external_example
```

The example includes an external scene factory and a stateful controller. A custom task declares its action and termination metrics via `task.action_adapter` and `task.metrics_adapter`. Tasks other than Push T need a custom controller. Dense force estimation for custom meshes needs a distance-sampling plugin. Visual reconstruction uses the archived MJB and can run independently of the original scene factory.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.benchmark --count 20 --output output/benchmark.json
.\.venv\Scripts\python.exe tools/check_index.py
git diff --check
```

The verification notes record current checks, known limitations, and sample paths. The file index describes the project's source and documentation files. [Verification notes (Chinese)](Doc/验收记录.md) · [Project file index (Chinese)](Doc/Index.md)

## License

This project is licensed under Apache License 2.0. [License](LICENSE)

## Acknowledgments

This project's 3DWS world model builds on [3D World Simulator](https://jwang771.github.io/3dworldsimulator/), which researchers at Columbia University and their collaborators introduced in [*Hybrid Particle-Voxel Dynamics for Multimodal 3D World Simulation*](https://arxiv.org/abs/2611.04492).
