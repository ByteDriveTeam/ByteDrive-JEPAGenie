# 3DWS 渲染后端

[文档索引](../../README.zh-CN.md) · [English](rendering.md)

Godot、MuJoCo OpenGL 与 Blender EEVEE 为全部六项 3DWS 任务提供 RGB。默认的 Godot 从共享的 MuJoCo 状态渲染布料、随形变的织纹和绳索。通过 `world3d.godot_executable` 指定本机安装路径，运行脚本和着色器随项目分发。

## 采集与原曝光重渲染

```powershell
$world3dEpisode = 'path/to/3dws-episode.h5'  # 改为原始回合路径
# 在线采集默认 Godot；也可用 --rgb-backend opengl 或 blender
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks pusht --rgb-backend godot
# 重建和导出默认复用原档；显式选择后端时按原曝光重渲染
.\.venv\Scripts\python.exe -B -m src.cli reconstruct $world3dEpisode --rgb-backend godot --output output/godot-derived.h5
.\.venv\Scripts\python.exe -B -m src.cli export $world3dEpisode --rgb-backend godot --output output/godot-export --array-format both
```

三条入口共用几何、相机标定、裁剪掩码及深度点云着色；切换后端不改变物理、深度、标签或点云坐标。重建和 export 也支持 `--rgb-backend opengl`、`blender` 和 `recorded`。

## Blender EEVEE

将 `world3d.blender_dir` 设为 Blender 安装目录，支持绝对路径或项目相对路径。将以下示例另存为 `blender.yaml`。已有验证使用 Blender 5.2.1。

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

Blender 使用 MuJoCo 的同帧状态和相机标定生成 RGB。深度、有效掩码和分割由 MuJoCo 提供。离线导出沿用原曝光帧和统一紧凑编码，为深度融合点云在原采样坐标上重新取色，并可用 `--frames` 先导出几帧查看效果。对 4.0.0 记录使用 4.0.1 离线重渲染时，会按归档场景重新编译并检查状态布局、相机标定和点云采样位置。

`world3d.blender_gpu_backend` 默认为 `auto`，也可在采集与离线重渲染时选用 `opengl` 或 `vulkan`。回合头和导出清单记录实际使用的 Blender 图形后端和设备。

已验证的 4.0.0 → 4.0.1 重放路径用于 3DWS 的显式重渲染。Python 跨版本直接读取此类档案时，使用 `EpisodeReader(..., allow_world3d_render_upgrade=True)`。

[渲染管线、缓存匹配与限制](../渲染管线.md)
