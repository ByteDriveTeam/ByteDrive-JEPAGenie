# Cluttered Push T collection

[Documentation index](../../README.md) · [简体中文](push-t.zh-CN.md)

`collect` records the standalone MuJoCo Push T environment with independently moving clutter. This data feeds the Push T MeanFlow model.

**Push T episode.** Overhead RGB, depth, semantic segmentation, optical flow, and contact-force maps.

![Multimodal preview of the T-shaped block and clutter on the table](../media/push-t-multimodal.png)

## Collect episodes

Run these commands from the repository root after [setting up the environment](../usage/setup.md).

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --mode feedback
.\.venv\Scripts\python.exe -m src.cli collect --mode random --metadata-only --seed 42 --episodes 5
```

The default output directory is `output/datasets/`, with one compact HDF5 file per episode. New episodes embed scene assets, so a single file can be moved, read, and rerendered. The shared `assets/<sha256>.zip` generated at initialization can still be reused. Keep the external assets directory alongside legacy schema 1 episodes.

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --episodes 4 --workers 2
```

Use `storage.episode_workers` or `--workers` to control the number of independent episode processes. Read about per-episode buffers and overlap before increasing the worker count. [HDF5 archives and memory](archives.md)

[Inspect and reconstruct](../usage/reconstruction.md) · [Export arrays and videos](../usage/export.md) · [MeanFlow training](../models/push-t-meanflow.md)

## Scene sampling and control

By default, collection runs for `simulation.duration_s`. Reaching a goal records an event and switches to a new goal. In `scene.sampling.mode: table`, the T's center of mass is sampled over its full feasible placement area, based on its rotated footprint and a 1.5 cm margin. The goal is drawn independently from positions at least 12 cm from the current T, where the T fits at the same orientation and the marker stays within bounds. The path to the goal may contain obstacles. At a T orientation of 0°, the approximate default sampling ranges for the center of mass and goal are X [−0.335, 0.335] m and Y [−0.282, 0.388] m. The ranges follow the footprint at other orientations. The pusher has a 70% chance of first trying a placement near the T. Otherwise, the collector samples across the table. It checks all candidates for initial overlap and table boundaries.

The default `feedback` policy mixes in random exploration with a 25% probability per action segment. Segments last 0.2–0.6 seconds. The random policy also holds actions briefly to avoid small displacements caused by changing direction every frame. The built-in table scene switches goals every 4 seconds, on confirmed success, or after a prolonged stall. Recording continues until the time limit. A switch moves the non-colliding marker and preserves the physical state of the objects. Per-frame `metadata.event` stores the active goal, its index, the reason for the switch, and metrics for the previous goal. Reconstruction restores the marker from the saved model patch.

With `controller.push_mode: feedback`, A* first routes the pusher to the side opposite the goal. The policy then chooses WASD actions from the goal direction and lateral error without running physics rollouts. `push_alignment_m: 0.02` sets the lateral correction scale. Segment-based exploration, goal switching, and the physics frequency use their own settings. Select `push_mode: predictive` for the original rollout policy. You can reduce its `prediction_frames: 5` setting explicitly. Rollouts reuse workspace memory and copy the full current state for each candidate. The policies produce different trajectories. Historical episodes reconstruct from saved state, and records without `push_mode` retain the `predictive` policy identity.

Set `simulation.end_on_success: true` to end an episode on success, `controller.exploration_probability: 0` for pure feedback, or `controller.action_hold_s: [0,0]` for a new random action on each frame. Set `controller.goal_resample_s: 0` to disable periodic switching. Continuous collection still switches on success or stalls. `scene.sampling.mode: legacy` uses `initial_jitter` and `initial_distance` for the original short paths near the center. Table mode samples from the full feasible area. Historical episodes reconstruct from the saved model, configuration, and patches.

Goal switches are recorded as external scene events and can serve as context for world-model training. Collection results include `goals_reached`, `goal_changes`, and `clutter_contact_frames`, the last counting frames with positive normal contact forces between clutter and the T or pusher. Fixed-duration episodes report `duration` on normal completion. Single-goal episodes report `success` or `timeout`. External scene factories define their own goals and switching logic.

## Configuration and randomization

Use `--config config/my_run.yaml` to recursively override defaults. Keep run parameters in YAML so they can be applied without changing Python code. [Default configuration ](../../config/default.yaml)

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

Pass `seg_semantic` or `seg_instance` to [reconstruct labels separately](../usage/reconstruction.md). The joint `seg` alias selects both.

## Goal marker visibility

The built-in goal marker is a solid disc close to the tabletop. `scene.target_radius` defaults to 2.5 cm and `scene.target_height` to 1 mm. Its color is randomized, collisions are disabled, and both its semantic and instance IDs are 3. New episodes use the disc. Existing episodes restore the marker from their saved assets.

To keep the goal as conditioning metadata, set `scene.hide_target` to true. It defaults to false.

```yaml
scene:
  hide_target: true
```

This setting hides the marker in online collection, metadata-only reconstruction, and single-episode or batch export, including compact archives, NPY/PNG, and combined or separate videos. RGB, depth, both segmentation maps, geometric flow, and depth baselines then show the scene behind the marker. Goal coordinates, goal-switch events, entities, and model properties are still stored as metadata. Physics, control, and goal detection are unchanged. External `RecordSession` instances add `event.goal` when the task includes a goal. External goal markers are detected from a registered entity with `class_name=target`, `role=target`, or a body named `target`. Unregistered child bodies inherit their entity.

Reconstruction and export read the archived `hide_target` setting. For older episodes without it, the default is false. Change the current default for future collection. To apply the same setting to an existing episode, pass an explicit override such as `hide-target.yaml`.

```powershell
$episode = 'path/to/push-t-episode.h5'  # Replace with the source episode path
.\.venv\Scripts\python.exe -m src.cli collect --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli export $episode --config hide-target.yaml --output output/exports/hidden-target
.\.venv\Scripts\python.exe -m src.cli export output/datasets --config hide-target.yaml --output output/exports/hidden-dataset
```

Changing this setting invalidates saved or cached images and optical flow for the changed scene. The pipeline regenerates the affected modalities and writes a new result while keeping the source file read-only. The export manifest records the applied value in `hide_target`. Override it with false to show the marker again.
