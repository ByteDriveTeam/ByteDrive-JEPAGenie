# 3DWS 相机、点云与指腹力契约

[架构与数据契约索引](../架构与数据契约.md)

## 归档字段

| 紧凑数组路径 | 类型和布局 | 语义 |
| --- | --- | --- |
| `point_cloud/xyz` | `float32[N,3]` | 每帧可变数量，米制世界坐标，任务框边界包含在内 |
| `point_cloud/color` | `uint8[N,3]` | 与坐标逐行对应的 RGB，表面材质结合环境漫反射 |
| `robot/cartesian_action` | `float32[2,10]` | 左、右臂，3D 位置、旋转矩阵前两列按列展开、归一化夹爪开合命令 |
| `robot/cartesian_state` | `float32[2,10]` | 同布局，测量位姿与归一化开度 |
| `robot/finger_contact_field` | `float32[2,2,H,W,3]` | 左、右臂和左、右指，仅内侧指腹，通道为 `Fn/Fu/Fv`，单位 N/格。默认 12×32 网格 |
| `robot/finger_contact_force` | `float32[2,2,4]` | 数值汇总，通道为内侧 `Fn` 总和、世界系 `Fx/Fy/Fz`，单位 N |
| `robot/finger_contact_position` | `float32[2,2,3]` | 同顺序的现有指端 site，米制世界 XYZ |
| `<camera>/rgb`、`<camera>/depth`、`<camera>/depth_valid` | 各相机独立宽高 | 沿用现有紧凑 RGB、米制深度和有效掩码 |
| `<camera>/seg_class`、`<camera>/seg_instance` | `int32[H,W]` | 稳定的刚体和柔体实体标签，零为背景 |

`world3d.record_robot_arrays: false` 跳过表中所有 `robot/` 数组与指腹诊断的生成和归档。原始 MuJoCo 积分状态、加速度、刚体运动学、原始碰撞接触和回放元数据始终记录。

## 相机标定、取景与裁剪

固定相机以任务框中心取景，并按输出宽高比和任务框角点计算视场角。`camera_workspace_margin` 控制余量，`fit_workspace` 可逐相机关闭。两台腕部相机以夹爪局部坐标放在指间上方，斜向抓取区域。启用 `clip_workspace` 时，按相机深度将可见像素反投影到世界坐标，并使用点云的任务框过滤。框外 RGB 和标签为零，深度为 NaN 且掩码为 false。裁剪沿用原始可见性，框外前景仍可能遮住框内表面。仅录 RGB 或分割时，内部仍渲染深度用于裁剪。新回合的场景描述记录有效相机参数，帧标定使用实际视场角。

## 点云采样

`world3d.point_cloud.mode` 支持 `geometry`、`depth` 和 `off`，默认为 `depth`。几何模式逐帧采样刚体和网格，以当帧位姿转到世界坐标。叠布按柔体三角面插值，绳索沿柔体线段生成圆环。相机遮挡后的表面也可被采到。静态表面与体素索引按场景复用，桌板仅取上表面。

深度模式由 `depth_every` 指定采样间隔，并总在终止帧采样。使用同一时刻选定相机的有效、未量化米制轴向深度及配准 RGB，经每台相机的内外参反投影到世界坐标。深度来自 OpenGL 渲染，覆盖由视角、遮挡和裁剪决定。采集与点云在同帧请求的相机图像共享一次渲染；点云额外请求的相机模态只在内存使用，图像归档遵循各相机原本的模态和帧间隔。历史图像不会进入新点云。

两种点云均按任务框裁剪，使用 `point_spacing_m`（默认 2.5 mm）体素去重并按 `max_points`（默认 24,576）限量。每个采样帧的 XYZ 和 RGB 使用紧凑归档的无损编码。关闭点云时跳过采样且档案没有这两个数组。

## 指腹力估计

四块指腹沿用原采集器的密集力估计。每帧读取已求解的内侧接触，按解析穿透或接触点核分布合力。每格的 `Fn` 以压缩为正，`Fu/Fv` 采用指腹局部轴的符号。无接触网格为零。每面参数随场景 `surfaces` 保存，各通道网格总和对应指腹的局部合力。物理快照另保留逐接触的 `contacts`。读取采用 `EpisodeReader.modality`，数值转存可按完整路径或 `point_cloud`、`robot` 前缀选择。历史标量力数组仍可读取。

## 预览与源帧

`export` 对 3D 档案生成点云、相机、指端力的组合与独立视频。点云按任务框使用固定正交投影，独立点云预览由 `export.point_cloud_view_size` 设置，默认 512×512。指腹力图从当前源帧的 `robot/finger_contact_field` 读取，每块指腹绘制 Fn、Fu、Fv 三张热力图。显示色标由 `export.finger_contact_scale_n` 设置，清单记录每个分量的取值区间。视频播放默认采用采集帧率，稀疏相机和深度点云画面延续最近采样，源帧号写入清单的 `camera_samples` 和 `point_cloud_sample`。数值包只保存源回合实际采样的数组。

[任务时序](world3d-collection.md#动作时刻与抓持事件) · [训练输入与 latent 缓存](world3d-latents.md)
