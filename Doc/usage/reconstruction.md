# Inspect and reconstruct episodes

[Documentation index](../../README.md) · [简体中文](reconstruction.zh-CN.md)

## Inspect and reconstruct Push T

For Push T episodes recorded with another MuJoCo version, reconstruction recompiles the embedded scene and checks the state layout before restoring physics. To select the latest top-level source episode from the default collection directory, run the following.

```powershell
$episode = (Get-ChildItem output\datasets\*.h5 | Where-Object Name -notlike '*.derived-*' | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
.\.venv\Scripts\python.exe -m src.cli inspect $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_semantic
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_instance
```

Reconstruction restores each output frame directly from the recorded state. It reuses saved images and force maps and computes any missing modalities. Accelerations and raw contact forces are read from the archive. Exact consistency checks apply to the same MuJoCo version and local rendering backend. Pixel values can vary across GPUs and drivers, and only sampled states are restored.

Use `seg` to select both labels. Previously stored semantic labels use the `seg_class` array path. The saved physics record remains available with all optional modalities disabled.

[Always-recorded fields](../data/archives.md)

## Inspect and reconstruct 3DWS

```powershell
$world3dEpisode = 'path/to/3dws-episode.h5'  # Replace with the source episode path
.\.venv\Scripts\python.exe -B -m src.cli inspect $world3dEpisode
.\.venv\Scripts\python.exe -B -m src.cli reconstruct $world3dEpisode --modalities robot,point_cloud
```

Use `robot` for recorded actions, state, and contact forces. Include `point_cloud` when the original episode contains it. The default RGB source is the original archive. See rendering options for explicit backend selection and supported replay across MuJoCo versions.

[3DWS rendering backends](rendering.md)

## Derived archives and cache reuse

By default, `reconstruct` writes `<episode-stem>.derived-<settings-hash>.h5` next to the source. A subsequent `export` on the original episode with `--preview-only` automatically reuses matching frames and modalities. Reconstruction with identical settings returns the existing complete result. If only some frames were reconstructed, the rest are computed as needed. Changing the source file, camera settings, or force parameters invalidates the corresponding cache.

For a custom reconstruction output path, pass it to `export` with `--derived` to reuse the result. A reconstructed archive in the unified format can also serve directly as episode input. Legacy derived caches that contain only modalities require the original scene archive. Export and reconstruction keep source files read-only. Frame subsets preserve the original indices and cumulative model patches, and both reader interfaces support them. If the next source frame and its corresponding optical flow are missing, forward flow for that pair is unavailable.

The classic renderer uses OpenGL, the force-field estimator uses NumPy on the CPU, and video encoding uses CPU libx264. Use `--preview-only` when you need only a preview. Full export also writes the compact numerical archive, and NPY compatibility mode writes NPY and PNG files. [Reconstruction and export benchmarks (Chinese)](../performance/replay.md)

[Export arrays and videos](export.md)
