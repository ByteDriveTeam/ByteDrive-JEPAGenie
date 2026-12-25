# 3DWS bimanual collection

[Documentation index](../../README.md) · [简体中文](world3d.zh-CN.md)

`collect-3d` uses ALOHA 2 for six tasks from Appendix C of the 3D World Simulator paper. The tasks are assembly, cloth folding, Push T, box closing, rope threading, and pen insertion. Episodes can record multiview RGB-D, continuous actions for both arms, fingertip contact forces, and workspace point clouds. Use `collect` for the standalone cluttered Push T environment. [3D World Simulator](https://jwang771.github.io/3dworldsimulator/)

**Cloth-folding episode.** Five RGB-D views, a colored point cloud, and a fingertip contact-force panel.

<img src="../media/3dws-cloth-multimodal.png" alt="Cloth-folding preview with overhead, front, and wrist RGB-D views, a point cloud, and fingertip force maps" width="480">

## Collect episodes

Prepare the [project environment](../usage/setup.md) first. To fetch the pinned ALOHA 2 assets and collect two tasks in parallel, run the following from the repository root. The worker count is bounded by the number of selected tasks.

```powershell
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git output/3dws-menagerie
git -C output/3dws-menagerie checkout eea4c7431b63da8278b0ff31638e0b0e941cec0e
git -C output/3dws-menagerie sparse-checkout set aloha
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks assembly,cloth --workers 2
```

Set `world3d.robot_assets` to use an existing ALOHA 2 model directory. Collection uses Godot for RGB by default. Point `world3d.godot_executable` to your installation or pass `--rgb-backend opengl`. Each run creates a new `run_*` directory under `world3d.output` with episodes grouped in task subdirectories and `summary.json` reporting published frames and any unmet quotas. Unmet quotas cause CLI exit code 2.

[RGB backend setup](../usage/rendering.md) · [Inspect and reconstruct](../usage/reconstruction.md) · [Export previews](../usage/export.md)

## Cameras, workspace, and point clouds

Save the following override as `cloth-random.yaml` and pass it with `--config`. The task-specific quota takes precedence over the shared quota, so this collects five random cloth episodes. [`config/default.yaml`](../../config/default.yaml)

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

```powershell
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config cloth-random.yaml
```

The default physics rate is 600 Hz, with physics snapshots and `robot/` arrays recorded at 50 Hz. The five RGB-D cameras and depth-derived point clouds sample every five recorded frames, giving a nominal rate of 10 Hz. Enabled cameras and point clouds also sample the terminal frame.

The overhead view uses 512×480. The two fixed oblique views use 448×480 and retain the archive names `front_left` and `front_right`. Both wrist views use 848×480. The three fixed cameras frame the full task workspace with a 3% frustum margin. Godot renders RGB and MuJoCo OpenGL renders depth. Each camera has independent settings for resolution, capture interval, `mount`, position, orientation, and modalities. You can add cameras by name or set `modalities: []` to disable image archiving for a camera. Fixed cameras frame the workspace automatically. Set `fit_workspace: false` to use manual `lookat` and `fovy` values. Use `clip_workspace` to control cropping per camera. [Camera layout](https://jwang771.github.io/3dworldsimulator/#how-it-works) · [Dataset specifications](https://github.com/jwang771/3d-world-simulator/blob/main/docs/data.md#datasets)

`world3d.workspace.lower/upper` defines the world-space XYZ bounds in meters for all six tasks. The defaults are symmetric along X and Y. Override either boundary per task with `world3d.limits.<task>.lower/upper`. The effective bounds govern end-effector motion, automatic framing for fixed cameras, and point-cloud cropping.

The default `world3d.point_cloud.mode: depth` back-projects synchronized RGB-D from selected cameras at the `depth_every` interval. With `cameras: []` it uses all cameras enabled for image capture. You can also explicitly select cameras dedicated to the point cloud. In `geometry` mode, the collector samples surfaces directly on every frame and uses only the top surface of the tabletop. Set the mode to `off` to disable point clouds. Both sampling modes use `world3d.point_spacing_m` and `world3d.max_points`, which default to 2.5 mm and 24,576 points. Adjust camera fill lighting with `world3d.light_intensity` and `world3d.light_fill`.

The point-cloud autoencoder can use sparse, paired XYZ/RGB frames. To collect data for the predictor, also keep `record_robot_arrays: true` and use `depth_every: 1` in depth mode or `geometry` mode so point clouds and action commands share the same frame timeline.

[Autoencoder inputs](../models/3dws-autoencoder.md) · [Predictor inputs](../models/3dws-predictor.md)

## Policy groups and quotas

Set episode counts and `expert_seconds`, `expert_mixed_seconds`, or `expert_random_seconds` in `world3d.quotas`. Override quotas per task under `world3d.limits.<task>.quotas`. Duration is the sum of the simulation time between the first and last archived frames of each episode. The collector skips a policy group when both quotas are zero.

All four policy groups end the episode when the task succeeds. Pure expert counts successful episodes toward its quota. `retries` controls retries, and `failure_limit` caps failed episodes saved separately in the `failure` group. Mixed expert, pure random, and expert plus random retain valid trajectories from successful, timed-out, and early-aborted episodes. With count-only quotas, exploration groups attempt each slot once. With duration quotas enabled, the collector checks both count and duration targets and applies each group's retry budget when attempts stop making progress. If an episode aborts before its first recorded frame, the run report still records the cause and any unmet quota.

Mixed expert collection draws one failure from `world3d.failure_templates.<task>` per episode. Use a single-entry list such as `box: [lost_lid_support]` to target a specific failure. Once the physics criteria confirm it, the collector records the failure frame and type and applies a segment of random perturbation before resuming. Failure activation and successful recovery are recorded separately. The default sampling pool contains 36 templates across the six tasks, including cloth-edge slip, incomplete spreading, and misaligned fold edges. [Failure templates and criteria (Chinese)](../architecture/world3d-collection.md#策略性失败模板)

`expert_random` interleaves full random policy segments, including random gripper commands, with expert operation. One expert segment runs before the first random segment. After each subsequent expert segment, `expert_random_probability` (default 0.25) determines whether to insert another. Random segments last `random_preference_frames` frames (default 20). The expert replans from the live state after each random segment. Episodes that end before the first random segment are also archived, with `random_frames` set to zero.

Enable this group with `world3d.quotas.expert_random` or `expert_random_seconds`. Both default to zero. This override collects three expert plus random episodes and can be used with `--tasks`.

```yaml
world3d:
  quotas: {expert: 0, expert_mixed: 0, random: 0, expert_random: 3}
```

`world3d.initial_randomization` specifies per-task initial translation and yaw ranges as half-widths, along with prop colors and the height of the rope arch. `world3d.cloth` controls cloth dimensions, initial wrinkles, mesh, and solver accuracy. The flat size defaults to 24×17 cm and can be set with `size_m`. The expert first attempts to spread the cloth and align it with the table axes, then folds it. `randomization.initial_state` records the sampled values. `robot/cartesian_action` stores per-frame actions for both arms, and `event.action_valid` flags executable actions, excluding the terminal record.

All six tasks move objects through joint actuation, collisions, and friction. `event.contact_grasps` records a grasp when both inner pads exert sufficient normal load on the same task object. The expert retries missed or lost grasps within the stage time limit. New episodes use `description.task.grasp_model=contact`, and historical episodes retain the recorded model and trajectory.

End-effector orientation commands support pitch, yaw, and roll about the tool's forward axis. Random segments sample roll independently for each arm. `world3d.max_rotation_rad_s` limits the combined angular speed, and `world3d.max_joint_target_speed_rad_s` limits the rate of change of joint position targets. For box closing, spherical tips on both end effectors support and push the lid based on the measured hinge angle.

## Four-hour collection presets

Both presets step physics at 450 Hz and record physical state, colored point clouds, actions and end-effector states for both arms, and finger-pad contact forces at 10 Hz. They also archive RGB, depth, and semantic segmentation from all five cameras at 10 Hz. Godot renders RGB and MuJoCo supplies depth and segmentation.

Each selected task has a target of 4 simulated hours. Successful expert trajectories contribute 105 minutes, mixed expert trajectories 120 minutes, and expert plus random trajectories 15 minutes. The episode limits for assembly, cloth, Push T, box closing, rope threading, and marker insertion are 45, 60, 30, 40, 60, and 50 simulated seconds, respectively.

- The all-task preset selects all six tasks for a combined target of 24 simulated hours. Runs go under `datasets_output/world3d-all-4h/`. Use `--tasks` to select one task or a comma-separated subset. [All-task preset](../../config/world3d-all-4h.yaml)
- The cloth preset selects only cloth folding and writes runs under `datasets_output/world3d-cloth-4h/`. [Cloth preset](../../config/world3d-cloth-4h.yaml)

```powershell
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-all-4h.yaml
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-all-4h.yaml --tasks assembly,rope
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-cloth-4h.yaml
```

3DWS collection uses `storage.write_mode: episode`. Frames with no depth baseline dependency are encoded during collection and held in memory. `storage.encoding_workers` controls encoding concurrency. At the end of the episode, the collector builds and writes the HDF5 file and atomically publishes it after closing it. The episode embeds the scene assets.

[Archive format](archives.md) · [Architecture and data contract (Chinese)](../architecture/world3d-collection.md)
