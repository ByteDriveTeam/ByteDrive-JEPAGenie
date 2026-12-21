# 3DWS rendering backends

[Documentation index](../../README.md) · [简体中文](rendering.zh-CN.md)

Godot, MuJoCo OpenGL, and Blender EEVEE provide RGB for all six 3DWS tasks. The default Godot renderer reads the shared MuJoCo state, including deforming cloth with a weave texture and rope. Configure `world3d.godot_executable` for your installation. Runtime scripts and shaders ship with the package.

## Collect and render original exposures

```powershell
$world3dEpisode = 'path/to/3dws-episode.h5'  # Replace with the source episode path
# Godot is the default for collection. You can also select opengl or blender.
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks pusht --rgb-backend godot
# Reconstruction and export reuse recorded RGB by default. An explicit backend renders the original exposure frames.
.\.venv\Scripts\python.exe -B -m src.cli reconstruct $world3dEpisode --rgb-backend godot --output output/godot-derived.h5
.\.venv\Scripts\python.exe -B -m src.cli export $world3dEpisode --rgb-backend godot --output output/godot-export --array-format both
```

All three commands share geometry, camera calibration, crop masks, and depth point-cloud color sampling. Changing the RGB backend preserves physics, depth, labels, and point-cloud coordinates. Reconstruction and export accept `opengl`, `blender`, and `recorded` in addition to `godot`.

## Blender EEVEE

Set `world3d.blender_dir` to your Blender installation directory, using an absolute or repository-relative path. Save the following as `blender.yaml`. The recorded checks used Blender 5.2.1.

```yaml
world3d:
  blender_dir: 'path/to/Blender'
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

The archive reader accepts recordings across versions. When the runtime version differs, it recompiles the embedded scene and verifies the recorded state layout before restoring a frame. 3DWS rerendering also verifies camera calibration and depth-cloud sampling coordinates.

[Rendering pipeline, cache matching, and limits (Chinese)](../渲染管线.md)
