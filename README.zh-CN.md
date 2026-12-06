# ByteDrive JEPAGenie

[English](README.md)

项目基于 MuJoCo 4.0。当前的多模态世界模型 v3 及其训练、验证和采样管线专用于复杂环境 Push T。独立的 3DWS 双臂管线借鉴了 3D World Simulator 的多模态三维仿真思路，通过采集、重建和导出轨迹为后续双臂模型开发准备数据。[3D World Simulator](https://jwang771.github.io/3dworldsimulator/)

## 3DWS 演示

[![3D 世界仿真宣传片封面，显示 ALOHA 2 双臂工作台的点云](Doc/media/3dws-promo-cover.jpg)](Doc/media/3dws-promo.mp4?raw=true)

[观看或下载宣传片（1080p MP4）](Doc/media/3dws-promo.mp4?raw=true)

视频展示六项双臂任务、多模态传感，以及 Godot、MuJoCo OpenGL 和 Blender EEVEE 三种渲染后端。片中的模型图反映制作时的设计。[当前模型架构与接口](Doc/模型与训练.md)

## 3DWS 双臂任务采集

`collect-3d` 使用 ALOHA 2 采集论文附录 C 的装配、叠布、推 T、关盒盖、穿绳和插笔任务。可记录多视角 RGB-D、双臂连续动作、指端接触力和工作区点云。复杂环境 Push T 的采集入口是 `collect`。

**叠布回合预览。** 展示五路 RGB-D、彩色点云和指端接触力面板。

<img src="Doc/media/3dws-cloth-multimodal.png" alt="叠布回合的俯视、前视和腕部 RGB-D 画面，以及点云和指端接触力图" width="480">

**体素占用。** 将叠布任务的单帧点云映射到 48 × 48 × 24 的体素网格，并沿三个坐标轴投影。

![叠布场景的体素占用和三轴正交投影](Doc/media/3dws-cloth-voxel-occupancy.png)

```powershell
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git output/3dws-menagerie
git -C output/3dws-menagerie checkout eea4c7431b63da8278b0ff31638e0b0e941cec0e
git -C output/3dws-menagerie sparse-checkout set aloha
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks assembly,cloth --workers 2
```

可将已有的 ALOHA 2 模型目录配置为 `world3d.robot_assets`。采集参数位于 `config/default.yaml` 的 `world3d` 节，通过 `--config` 覆盖。例如只采指定任务的随机回合，并独立设置两台相机。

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

默认启用顶视、左右前视和左右腕部五路 RGB-D，RGB 使用 Godot，深度使用 MuJoCo OpenGL，以 848×480、10 Hz 采集。每路可分别覆盖尺寸、间隔、`mount`、位置、朝向和模态，也可新增名称。`modalities: []` 关闭该相机的图像存档。固定相机默认围绕任务框取景，`fit_workspace: false` 使用手动 `lookat` 与 `fovy`；`clip_workspace` 可逐相机控制画面裁剪。[论文相机布置](https://jwang771.github.io/3dworldsimulator/#how-it-works) · [公开数据采集规格](https://github.com/jwang771/3d-world-simulator/blob/main/docs/data.md#datasets)

`world3d.workspace.lower/upper` 设置六项任务共用的世界 XYZ 边界，单位是米，默认在 X/Y 上对称。个别任务可用 `world3d.limits.<任务名>.lower/upper` 覆盖任一侧边界。有效范围决定末端活动边界、固定相机自动取景和点云裁剪。

`world3d.point_cloud.mode` 默认为 `depth`，按 `depth_every` 同步反投影选定相机的 RGB-D。`cameras: []` 使用全部启用图像采集的相机，也可显式指定仅供点云使用的相机。`geometry` 每帧直接采样表面，桌板仅取上表面。`off` 关闭点云。两种采样模式同样使用 `world3d.point_spacing_m` 和 `world3d.max_points`，默认 2.5 mm 和 24,576 点。相机补光可通过 `world3d.light_intensity` 和 `world3d.light_fill` 调节。

运行结果及保存的总帧数写入 `summary.json`。可用 `src.cli inspect` 查看回合，用 `src.cli reconstruct <episode.h5> --modalities robot` 转存动作、状态和接触力，启用点云的回合还能加入 `point_cloud`。[架构与数据契约](Doc/架构与数据契约.md)

3DWS 采集使用 `storage.write_mode: episode`。无深度基准依赖的帧在采集期间编码并保存在内存，由 `storage.encoding_workers` 控制编码并发。回合收尾时才构建并写入 HDF5，关闭后原子发布。场景资产内嵌在回合文件中。

```powershell
.\.venv\Scripts\python.exe -B -m src.cli export <episode.h5> --output output/world3d-preview --preview-only
```

3D 回合的组合视频显示已采集的相机、彩色点云、四块内侧指腹的稠密接触力图和帧时间。使用 `--modalities robot/finger_contact_field --video-mode separate` 可单独导出 Fn、Fu、Fv，`export.finger_contact_scale_n` 为每格牛顿数的显示满量程。使用 `--modalities point_cloud` 可单独查看点云，`--video-mode both` 可另存各视图。独立点云视图默认是 512×512，由 `export.point_cloud_view_size` 设置。低频相机与深度点云沿用最近采样，并标明源帧号。

3DWS 默认材质包含随网格变形的布料织纹，并使用现有 OpenGL 灯光。可通过以下配置在采集和离线导出中选用 Blender EEVEE。安装目录可以是绝对路径，也可以相对于项目根目录。实测使用 Blender 5.2.1 LTS。

Godot、MuJoCo OpenGL 和 Blender 均支持六项任务的在线采集、重建和 export。Godot 默认使用本机安装的 `D:/APP/Godot/Godot_v4.7.1-stable_mono_win64_console.exe`；在其他机器上修改 `world3d.godot_executable`。Godot 渲染进程只更新图像，不运行物理；布料和绳索也使用同一 MuJoCo 状态。运行源码和着色器随项目分发，`output` 仅保存验证数据和生成结果。

```powershell
# 在线采集默认 Godot；也可用 --rgb-backend opengl 或 blender
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks pusht --rgb-backend godot
# 重建和导出默认复用原档；显式选择后端时按原曝光重渲染
.\.venv\Scripts\python.exe -B -m src.cli reconstruct <episode.h5> --rgb-backend godot --output output/godot-derived.h5
.\.venv\Scripts\python.exe -B -m src.cli export <episode.h5> --rgb-backend godot --output output/godot-export --array-format both
```

三条入口共用几何、相机标定、裁剪掩码及深度点云着色；切换后端不改变物理、深度、标签或点云坐标。重建和 export 也支持 `--rgb-backend opengl`、`blender` 和 `recorded`。Godot 设置、跨版本记录和运行约束见 [渲染管线](Doc/渲染管线.md)。原有 Blender YAML 用法保留：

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
.\.venv\Scripts\python.exe -B -m src.cli export <episode.h5> --config blender.yaml --output output/blender-export --array-format both
```

Blender 使用 MuJoCo 的同帧状态和相机标定生成 RGB。深度、有效掩码和分割由 MuJoCo 提供。离线导出沿用原曝光帧和统一紧凑编码，为深度融合点云在原采样坐标上重新取色，并可用 `--frames` 先导出几帧查看效果。对 4.0.0 记录使用 4.0.1 离线重渲染时，会按归档场景重新编译并检查状态布局、相机标定和点云采样位置。

`world3d.blender_gpu_backend` 默认为 `auto`，也可在采集与离线重渲染时选用 `opengl` 或 `vulkan`。回合头和导出清单记录实际使用的 Blender 图形后端和设备。

在 `world3d.quotas` 设置回合数及 `expert_seconds`、`expert_mixed_seconds` 或 `expert_random_seconds`，也可在 `world3d.limits.<任务>.quotas` 中覆盖。时长按归档首尾帧的仿真时间差累计。两项配额均为零时跳过该组。

四组都在达到任务成功条件时结束当前回合。纯专家只累计成功轨迹，`retries` 和 `failure_limit` 只用于纯专家。混合专家、纯随机和专家＋随机各自归档成功、超时和提前中止前的有效轨迹。固定回合数模式每个名额独立尝试一次，时长模式继续采新回合直到达到目标，在用完计划回合数后遇到零时长进展就结束。预沉降阶段中止且尚无记录帧时，运行报告记录原因和剩余配额。

`config/world3d-cloth-4h.yaml` 归档叠布的原始物理状态、彩色点云、双臂动作、末端状态和指腹接触力。每回合最多 30 个仿真秒，物理步进为 450 Hz，物理状态和 `robot/` 数组记录为 50 Hz，点云采样为 10 Hz。五路相机临时生成 Godot RGB 和 MuJoCo 深度，用于点云坐标与着色。目标为纯专家成功轨迹 45 分钟、混合专家已归档轨迹 2 小时、专家＋随机已归档轨迹 15 分钟，合计 3 个仿真小时。配置文件名和输出路径沿用历史命名，输出写入 `datasets_output/world3d-cloth-6h`。

```powershell
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-cloth-4h.yaml
```

`world3d.initial_randomization` 按任务给出初始平移和偏航半幅，并配置道具配色和绳索起拱高度。`world3d.cloth` 控制布料尺寸、未展平褶皱、网格和求解精度，默认平展尺寸为 24×17 cm，通过 `size_m` 设置。叠布专家先尝试展开并沿桌面坐标摆正，再执行折叠。回合的 `randomization.initial_state` 保存实际采样值。`robot/cartesian_action` 保存逐帧双臂动作，`event.action_valid` 区分可执行动作与末帧记录。

所有 3D 任务仅由关节驱动、碰撞和摩擦改变物体状态。两侧内指腹都对同一任务物体施加足够法向载荷时，`event.contact_grasps` 才记录持物。抓空或夹持丢失的专家阶段按时限重试。新回合以 `description.task.grasp_model=contact` 标识，历史回合仍保留其原始模型与轨迹。

3D 任务的末端姿态支持俯仰、偏航和绕工具前向轴的横滚。随机段为两臂分别采样横滚目标。`world3d.max_rotation_rad_s` 限制三轴合成角速度，`world3d.max_joint_target_speed_rad_s` 限制关节位置指令的变化率。关盖用两臂末端的球头接触盒盖，随实测铰链角度扶推。

混合专家每回合从 `world3d.failure_templates.<任务名>` 抽取一种故障。可设为单元素列表定向采集，例如 `box: [lost_lid_support]`。物理指标确认故障后，记录故障帧与类型，再经过一段随机扰动继续操作。是否触发故障和是否恢复成功分别记录。 [失败模板和判据](Doc/架构与数据契约.md)

六项任务的 36 种失败模板全部进入默认抽样池，叠布包含布边滑脱、展开不足和折边错位。

`expert_random` 在专家操作中穿插完整的纯随机策略，包含随机开合夹爪。先执行一个专家段，再执行首个随机段。之后每完成一个专家段，以 `expert_random_probability`（默认 0.25）决定是否插入下一段。每段长 `random_preference_frames` 帧，默认 20 帧。随机段结束后从实时状态重新规划专家操作。首个随机段前结束的回合也归档，`random_frames` 为零。

通过 `world3d.quotas.expert_random` 和 `expert_random_seconds` 启用，两者默认均为零。以下配置只采 3 条专家＋随机回合，可与 `--tasks` 一起使用。

```yaml
world3d:
  quotas: {expert: 0, expert_mixed: 0, random: 0, expert_random: 3}
```

## 复杂环境 Push T

### 采集与重建

Windows 上直接调用项目虚拟环境的 Python。新建环境时使用 Python 3.12，并安装 `requirements-lock.txt` 中的版本，其中 MuJoCo 固定为 4.0.0。对已有 Push T 回合执行 `inspect`、`reconstruct` 或 `export` 时，使用与采集时相同的 MuJoCo 版本。

**Push T 回合预览。** 展示俯视 RGB、深度、语义分割、光流和接触力图。

![带有 T 形推块和桌面障碍物的 Push T 多模态预览](Doc/media/push-t-multimodal.png)

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --mode feedback
.\.venv\Scripts\python.exe -m src.cli collect --mode random --metadata-only --seed 42 --episodes 5
```

默认写入 `output/datasets/`，每个回合一个统一紧凑 HDF5。新回合内嵌场景资产，单个文件即可移动、读取和重渲染；初始化产生的共享 `assets/<sha256>.zip` 可继续复用。旧版 schema=1 回合仍需随文件保留外部 assets 目录。

Push T 默认使用 `storage.write_mode: episode`。采集时把原始数组和事件复制到内存，回合收尾时批量编码并构建完整的内存 HDF5 镜像，再通过一次应用层写入生成 partial 文件，关闭后原子发布。操作系统可能把这次写入拆成多个磁盘请求。共享的场景资产 ZIP 在初始化时单独保存一次。紧凑导出 `arrays.h5` 同样先累积所选帧，匹配的已有载荷直接复用，其余数组在收尾时编码并统一写盘。

`storage.encoding_workers: 4` 控制 episode 收尾的并行数组编码，设为 1 可串行执行；每个回合的 HDF5 由其唯一写入线程按顺序操作。`storage.overlap_episodes: true` 在多回合 episode 采集中将上一回合编码/写盘与下一回合物理/渲染重叠，最多一个后台回合；所有 OpenGL 操作留在主线程，collect 返回前等待全部文件发布，后台异常会传回调用方。单回合及 stream 保持同步，设为 false 可关闭重叠。相机 Depth/Seg 共享一次绘制和读回，全模态每帧由三次绘制减为两次；光流继续复用未量化几何与精确匹配的静态投影，遮挡仍逐帧检查。采集、重建与导出共用这些实现。性能测量及复测方法见 [重建与导出性能](Doc/重建与导出性能.md)。

内存按未压缩数组而非最终文件大小计算：例如单相机 512×512、20 秒/30 Hz 全模态含光流约需 4.4 GiB 纯模态缓冲，另加物理/事件和压缩 HDF5 镜像等临时内存；当前相机默认 256×256。启用跨回合重叠时，最多保留两个回合的原始缓冲，不累积整个数据集；内存紧张时可关闭 overlap_episodes。`write_mode: stream` 可恢复逐帧追加方式，使用同一紧凑格式；`flush_every` 仅该模式生效。可捕获异常会尝试将已累积完整帧写为未完成 partial；进程被强制结束或断电时，内存模式没有当前回合的磁盘恢复前缀。

在线采集、仅元数据后补齐、reconstruct 和紧凑 export 共用同一个 ArrayArchiveWriter：

| 内容 | 所有新回合文件共同契约 |
| --- | --- |
| 格式 | schema_version=2、array_archive_version=3；每源帧的 arrays / physics / metadata，共享 baselines |
| RGB / 深度 / 光流 | 相同 6-bit RGB、基准深度残差和量化稀疏光流编码 |
| 标签、力图、物理记录 | 同样无损，保持原 dtype / shape / 单位 |
| 场景资产 | 同样内嵌完整模型资产，支持独立精确状态恢复和重渲染 |
| 读取 | EpisodeReader / FrameResolver 用于场景，ArrayArchiveReader 用于直接数值读取，两类接口都可打开在线与离线结果 |

仅元数据采集使用相同结构，只是暂时没有模态数组；补齐后仍是相同格式。相同场景状态和精度下，在线/离线模态解码值与编码载荷一致；文件整体字节数可以因来源、配置中的采样开关、时间统计和缓存身份属性不同而不同。已保存模态优先复用，重复导出相同精度不会叠加量化误差。旧版无损回合、旧独立数值包 1/2 和旧派生缓存保留只读兼容；不改写旧文件，导出或 reconstruct 可另存统一格式。

默认录满 `simulation.duration_s`，到达目标仅记录事件并换目标，不提前结束。`scene.sampling.mode: table` 根据旋转后 T 的真实轮廓和 1.5 cm 边界余量，在整个可放区域采样质心；目标独立采样到同一朝向 T 可放且标识不越界的区域，距当前 T 至少 12 cm，不要求途中无障碍。不存在固定的中心小范围限制：例如 T 朝向为 0° 时，默认质心和目标的可采样 X 约为 [-0.335,0.335]、Y 约为 [-0.282,0.388] m，其他朝向随轮廓变化。推块有 70% 概率优先尝试 T 附近位置，其余在全桌面采样，均检查初始重叠与边界。

默认 `feedback` 按持续动作段混入 25% 概率的随机探索；动作段为 0.2–0.6 s。纯随机模式同样保持动作一小段时间，避免每帧换向导致位移过小。内置 table 场景每 4 s、确认到达目标或发生长期卡滞时切换目标；记录持续到时间上限。切换只移动禁碰撞的目标标识，不重置物体状态。逐帧 `metadata.event` 保存生效目标、目标序号、切换原因和原目标指标，模型位置补丁同步保存标识位置，重建时不会重新抽样。

`controller.push_mode: feedback` 默认先按 A* 绕到目标反方向，再用目标方向和横向误差选择 WASD，不执行内部物理预演；`push_alignment_m: 0.02` 控制横向校正尺度。按段随机探索、换目标和物理频率保持原设置。需要原预测策略时设 `push_mode: predictive`，其 `prediction_frames: 5` 可显式减小；预演工作区复用，但每个候选都完整复制当前状态。两种推动策略会产生不同轨迹，历史回合仍按保存状态重建；旧记录缺少 push_mode 时保留 predictive 的策略身份。

纯 compact 数值导出且关闭视频时跳过显示图。同设置归档直接校验并复用模态、物理和基准载荷，无需先解码或创建仿真资源；自动深度显示范围只读取每台相机首帧深度/掩码及其引用基准，fixed 范围连这一步也跳过。缺失模态只量化一次，编码复用整数码；同精度改变包表示也从整数码转码，不先还原浮点再量化。帧读取和基准准备避免重复恢复，物理字段按需加载，长回合光流补写按源帧号直接定位。输出继续使用 schema_version=2 / array_archive_version=3，dtype、单位和精度不变。

编码线程按帧合并数组任务，最多预取 `2×storage.encoding_workers` 帧，HDF5 仍由唯一写入线程操作。`storage.episode_workers` 与 `export.episode_workers` 控制独立回合进程数，默认 1；目录导出和 collect 可用 `--workers 2` 开启双进程，不生成额外缓存或副本。采集多进程替代原跨回合重叠，每个进程拥有一个回合缓冲及自己的模型、GL 和 HDF5。Windows 外部 Python 程序启用多进程时应在 `if __name__ == '__main__':` 中调用；CLI 已处理入口保护。示例：

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --episodes 4 --workers 2
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/parallel-export --no-video --workers 2
```

相关选项都在统一 YAML 中：`simulation.end_on_success: true` 恢复成功后结束；`controller.exploration_probability: 0` 为纯反馈；`controller.action_hold_s: [0,0]` 为逐帧随机动作；`controller.goal_resample_s: 0` 关闭定期切换（持续采集仍会在成功/卡滞后换目标）。`scene.sampling.mode: legacy` 使用原来的 `initial_jitter` / `initial_distance` 中心短路径采样；table 模式不使用这两个旧字段。历史数据始终按保存的模型、配置和补丁重建，不会套用新的布局默认值。

目标切换是已记录的外部场景事件；构建世界模型训练样本时，可将目标及切换事件作为场景上下文。采集结果额外给出 `goals_reached`、`goal_changes` 和 `clutter_contact_frames`，最后一项统计 T/推块与杂物有正法向力的记录帧数。固定时长正常完成的 status 为 duration，单目标模式仍为 success/timeout。外部场景工厂由自身定义目标，不自动套用内置换目标逻辑。

```powershell
$episode = (Get-ChildItem output\datasets\*.h5 | Where-Object Name -notlike '*.derived-*' | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
.\.venv\Scripts\python.exe -m src.cli inspect $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only
.\.venv\Scripts\python.exe -m src.cli export $episode --frames 0,30,60 --no-video --output output/numeric-example
```

`export` 默认生成紧凑数值包 `arrays.h5`、组合视频及清单，不再展开大量 NPY/逐帧 PNG。`--preview-only` 只生成视频和清单；组合模式另有三张综合预览。选择不连续帧时，各视频按同一选择顺序播放，原始帧号/时间保存在清单中，组合画面另有时间标题。

### 模型与训练

内置训练器读取符合复杂环境 Push T 数据契约的紧凑 HDF5（`schema_version=2`、`array_archive_version=3`）。采集回合和紧凑导出的 `arrays.h5` 都可作为输入，前提是保留连续源帧、前向光流配对、所选相机的 RGB、深度、光流及掩码、语义和实例分割，以及桌面和物块力图。离线统计默认扫描 `output/datasets`，也可通过 `training.data` 指向符合该契约的档案目录。NPY/PNG 导出供外部工具使用。

当前 v3 模型使用 Full/Low 骨干、BlockAttnRes、AdaFuse、只读内容 CLS、寄存器、MeanFlow 和全局 VISReg。桌面力与物块力独立编码并做离线标准化。v3 使用 Patch 内轻量卷积、动作 AdaLN、时间 RoPE 和只读条件 K/V，去噪时间按 MeanFlow 角频率及独立双 MLP 编码，损失使用停止梯度的自适应权重并记录稳定性指标。默认输入编码约 2.44M 参数，全模型约 31.37M 参数。旧 v1/v2 检查点需重新训练，可复用符合契约的采集数据、标准化统计和投影表。训练使用可选依赖 `.[train]`。配置、安装、统计、训练、续训和采样命令见 [模型与训练](Doc/模型与训练.md)。

默认训练窗口为 2 秒、步长 1 秒，按 0–2、1–3、2–4 秒切分。30 Hz 下每窗 60 帧，共 20 个三帧块。训练集和验证集先按源回合划分，再在加载时丢弃源回合末端标注不全的块和不足 2 秒的尾窗。更改窗口或步长时，可复用原标准化，使用新的训练输出目录启动训练。

默认 100 个 epoch 中，第 97–100 个 epoch 强制使用 FP32，第 99–100 个 epoch 仅训练 MeanFlow 预测头。进入这两个阶段时，CUDA 按最长真实窗口探测前向、反向显存，自适应调整批大小与梯度累计，保持 `批大小 × 累计步数 × GPU 数` 恒定。CPU 始终使用 FP32 和配置的批大小。冻结范围及续训约束见 [精度退火](Doc/模型与训练.md#精度退火与预测头微调)。

## 紧凑数值导出

```powershell
# 支持单回合或数据集目录；只导出压缩深度、光流、掩码及无损物理记录
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/compact --no-video --modalities depth,flow

# 兼容原来的逐帧 NPY/PNG；both 同时写两种格式，适合数值比较
.\.venv\Scripts\python.exe -m src.cli export $episode --output output/npy --array-format npy --no-video
```

深度以只含 table/walls 的真实渲染结果为基准，分别量化实际深度与基准深度后作整数差，避免两次舍入叠加误差。仅保存非零残差及 NaN 掩码；每个不同基准在包内只存一次。基准根据逐帧标定、基准几何姿态/尺寸/颜色属性识别，相机或基准变化时自动更新，支持倾斜、多相机和动态模型补丁。外部场景按 `baseline_classes` 指定类别；没有这些类别时仍可使用绝对量化编码。

光流按固定像素步长量化，零运动和量化后为零的浮点小噪声不占稀疏条目，NaN、flow_valid、flow_visible 分别保留。固定 `storage.numeric_export.depth_encoding: runs`（深度基准残差连续区段）和 `flow_encoding: runs`（光流逐像素共享区段），沿用此前高压缩率的基准/稀疏方案，每个数组只压缩一次，不再逐帧试压三种候选。需要时可显式选择 dense/coo/runs；不会运行自动扫描。固定方案不保证对所有场景都产生最小包，但量化精度与原格式保持一致。包使用字节重排和 zlib，无新增依赖；带 CRC32 检测损坏。超出安全整数范围或含 Inf 时整数组回退浮点无损编码，不截断。在线采集、元数据补齐和紧凑导出保存并遵循同一编码设置；旧记录缺少这两个字段时补当前默认，已保存字段优先，解码始终读取包头。

默认 RGB 每通道 6-bit 均匀离散量化，每通道 64 级，保持原空间分辨率，不做空间滤波、色度降采样或抖动。编码 q=round(x×63/255)，解码 x'=round(q×255/63)，输出仍为 uint8 RGB，原 0–255 范围内最大通道误差为 2；与已选中的 quant6 预览完全一致。桌面渐变可能出现条带，锐利边界不引入 JPEG 式压缩伪影。量化码再使用 zlib 压缩；rgb_bits 可设为 1–8，8 为无损。

默认深度步长 0.0001 m（100 微米），有限值误差约不超过 50 微米加输出浮点舍入；光流步长 1/64 px，逐通道误差约不超过 1/128 px。语义/实例整数标签、力值、掩码，以及 state/qacc/qacc_warmstart/bodies/contacts 均无损。在线与离线写入都执行相同量化；NPY 兼容导出保存读取/重建得到的数值，不会恢复已经量化丢弃的信息。视频预览不作为数值存储真值。改变精度通过显式配置覆盖，例如：

```yaml
storage:
  numeric_export:
    format: compact
    rgb_bits: 6  # 8 恢复无损 RGB
    depth_step_m: 0.0001
    flow_step_px: 0.015625
    baseline_classes: [table, walls]
    compression_level: 6
```

这些配置影响数据存储，默认使用回合保存值，`export --config <文件.yaml>` 和 `--array-format` 显式覆盖优先。没有 numeric_export 节的旧回合仅补充该节当前默认值；有该节但缺少新增 rgb_bits 时仅补当前默认位宽。其他保存参数及明确保存的位宽不变。解码一律读取包内精度，不受之后的默认配置变化影响。`arrays.h5` 自包含所选模态、掩码、基准、标签表、相机标定、帧事件及无损物理数组，数值读取不需要原回合资产或重新渲染：

```python
from data import ArrayArchiveReader

with ArrayArchiveReader('output/compact/回合名/arrays.h5') as reader:
    frame_id = reader.indices[0]  # 源帧号，可能是不连续选择
    depth = reader.array(frame_id, 'overhead/depth')  # float32，单位 m
    flow = reader.array(frame_id, 'overhead/flow')    # float32[...,2]，单位 px
    valid = reader.array(frame_id, 'overhead/flow_valid')
    qacc = reader.physics(frame_id, 'qacc')          # 无损
    metadata = reader.metadata(frame_id)
```

所有新回合统一使用 schema_version=2 / array_archive_version=3，与位宽和生成来源无关。每个 RGB 编码包自身保存位宽和还原公式，因此旧文件不会被新默认值重新解释。完整关闭后从 partial 原子发布，已有包拒绝覆盖。manifest.numeric_export 保存实际设置、路径、原始数组字节数、完整文件大小及倍率；新包大小还包括内嵌模型资产。倍率参考原始数值数组，不包含视频/PNG；它随场景复杂度、运动比例和帧数变化。

## 可视化和独立模态视频

组合布局将 RGB 和 Depth 放在上方作为主图，下方紧凑排列语义 Seg、光流、桌面力及四侧力图，辅助图宽度是主图的一半。默认以光流替换实例显示，原始实例标签保留；可使用 `--instance-view instance` 恢复实例显示，或 `--instance-view both` 同时显示。标题放在大图外，相机位置、视场角、取景及原始帧均保持不变。主图宽度由 `export.layout.main_width` 控制，当前为 256。

```powershell
# 各模态各自输出视频，不组合；$episode 为上面的原始回合路径
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --output output/exports/separate

# 仅输出 RGB、Depth、语义 Seg 和光流；不会计算不需要的力视频
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --modalities rgb,depth,seg_semantic,flow --output output/exports/cameras

# 同时生成组合视频和各独立视频
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode both --output output/exports/both

# 恢复原实例显示；也可设 both 同时显示实例和光流
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --instance-view instance --output output/exports/instances
```

将输入改为数据集目录即可批量导出，使用 `--output` 指定目标目录：

```powershell
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/exports/batch --preview-only --video-mode separate
```

程序递归查找 `.h5` / `.hdf5` 原始回合，按“相对子目录 / 源文件名去掉扩展名”组织输出。例如 `datasets/episode_a.h5` 写入 `batch/episode_a/`，`datasets/group_b/episode_a.h5` 写入 `batch/group_b/episode_a/`。每个回合目录内仍有自己的 `manifest.json` 和 `videos/`，无需手动设置每个输出路径。目标目录可以位于数据集内部，扫描时会排除该输出子树。

批量模式同样支持 `--config`、`--frames`、`--modalities`、`--no-video` 及三种视频模式；其中帧选择独立应用到每个回合，负数相对各自末帧计算。每个回合独立读取保存的数据参数，显示读取当前默认值，显式配置最后覆盖；不会把首个回合的相机参数用于其他回合。同目录的匹配派生缓存自动复用，缓存文件（包括改名后的缓存）、未完成记录及其他格式的 HDF5 不参与导出；批量模式不接受单回合专用的 `--derived` 列表。

终端显示逐回合进度，目标根目录的 `batch_manifest.json` 记录输入/输出映射、成功数、跳过原因及失败详情。单个损坏文件、缺失资产、帧号越界或输出冲突不会中断后续回合，但存在任何失败时 CLI 最终返回非零退出码。已有回合输出拒绝覆盖；调整配置后请使用新的目标目录。再次执行时只更新根目录的批次清单，不会覆盖已有回合清单或视频。源目录无可处理文件及输出路径映射冲突在开始导出前报错。

默认独立相机视频位于 `videos/overhead/rgb.mp4`、`depth.mp4`、`seg_semantic.mp4`、`flow.mp4`，使用原始空间分辨率，没有标题、时间或其他模态覆盖。恢复实例显示后输出 `seg_instance.mp4`。每个力面分别输出 `videos/force/<面名>/fn.mp4`、`fu.mp4`、`fv.mp4`，保留各力图的原始空间分辨率。默认场景一共有 19 个独立视频，视频模式 `both` 再加 1 个组合视频；所有视频帧数/顺序一致。显式 `--modalities` 是精确选择：指定 `seg_instance` 会显示实例，指定 `flow` 才生成光流，不额外添加默认模态；`seg` 仍是两种分割的别名。

光流由原始相邻记录帧的深度、逐几何姿态和逐相机标定做刚性表面投影计算，包含平移、旋转和相机运动；不使用 RGB 运动估计。解码数值为 float32 H×W×2，通道是向右 du、向下 dv，单位为像素/原始记录帧间隔；抽帧 `0,30,60` 时仍计算 `0→1、30→31、60→61`。flow_valid 表示几何位移可计算；遮挡/出画的点仍可有位移，flow_visible 单独标明下一帧是否可见（几何 ID 和深度一致性的栅格近似）。末帧没有下一帧，位移为 NaN、两个掩码均为 False，不伪装成零运动。几何尺寸改变或不受支持的非刚性表面也不产生有效对应。帧配对与实际 `dt_s` 写入清单和逐帧元数据。NPY 模式沿用对应的 flow.npy / flow_valid.npy / flow_visible.npy 文件。

光流显示规则整段固定：色相表示方向，右移为红色，饱和度随位移增大，静止为白色，无效为黑色；`export.flow_display.max_displacement_px` 是颜色饱和的固定像素位移，默认 12，可调低以突出小运动。`export.instance_view` 的 flow/instance/both 决定默认显示选择；两项均按当前默认值或显式覆盖读取。已有光流和匹配缓存直接复用；缺失时从精确帧状态渲染未量化的几何深度，避免拿已量化深度重新计算光流。`modalities.flow.enabled/every` 控制在线保存，reconstruct 和 export 支持 flow。在线前向光流在下一输出帧到达时补齐前一帧，末帧保存全无效结果。

语义与实例共用固定 ID→RGB 规则：背景 0 为黑色，其余先令 `h=(id×0.618033988749895) mod 1`，再将 `HSV(h,0.75,0.95)` 转为 RGB 并四舍五入到 uint8。颜色与随机化后的物体外观无关。实例 ID 默认为桌面 1、全部挡板 2、目标 3、T 4、推块 5，之后按创建顺序给球体 6–11、杂物方块 12–17；回合内稳定，但同类杂物编号和外观没有跨回合固定关系，不能把确定的 ID 色表等同于从单张 RGB 可预测的物体身份。旧数据的实例表以其保存值为准。

内置语义类别如下；同类所有实例使用相同语义色。外部程序的类别由其 `SceneSpec.entities` 定义，实际类别与两套 RGB 色表写入导出清单的 `semantic_classes` 和 `label_coloring`。

| 语义 ID | 类别 | RGB / 十六进制 |
| --- | --- | --- |
| 0 | 背景或未注册实体 | 0, 0, 0 / #000000 |
| 1 | table：工作台 | 61, 114, 242 / #3D72F2 |
| 2 | walls：全部挡板 | 167, 242, 61 / #A7F23D |
| 3 | target：目标标识 | 242, 61, 220 / #F23DDC |
| 4 | t：T 形刚体 | 61, 242, 212 / #3DF2D4 |
| 5 | pusher：推动方块 | 242, 159, 61 / #F29F3D |
| 6 | sphere：杂物球体 | 106, 61, 242 / #6A3DF2 |
| 7 | box：杂物方块 | 68, 242, 61 / #44F23D |

Depth 默认采用连续彩色色带 spectrum：由远到近经过蓝紫、蓝青、青绿和黄色，在配置的 RGB 色点间逐像素插值。首帧有效深度范围两端各留 2 cm 余量，gamma=1.0，避免颜色过度饱和。同一相机整段视频保持范围和色带不变，球面、斜面上的连续深度变化不会逐帧重新拉伸。画面不添加色条或标尺；范围、色点、gamma、视频尺寸、来源通道与类别表只写入 manifest。对多个回合希望使用同一深度显示映射时，可用 YAML 固定范围，例如：

```yaml
export:
  depth_range_m: [1.20, 1.32]
  depth_display: {mode: fixed, gamma: 1.0, near_bright: true, palette: spectrum}
```

保存为配置文件后传入 `export --config <文件.yaml>` 可进行本次显式覆盖。平时直接修改当前 `config/default.yaml` 的 `export` 节即可影响下一次导出，回合中保存的旧 palette 不再覆盖它。`color_stops` 可定制 spectrum 色带；`palette: gray` 为灰阶，`palette: heatmap` 为原热力映射。`padding_m` 越大对比越柔和。布局和调色设置不会使原始图像重建缓存失效。独立视频使用 H.264 yuv444p；Depth 视频是归一化显示图、Seg 视频是标签伪彩图。视频调色仅用于显示，数值数组按档案声明的精度解码。

导出时配置按职责选择来源：

| 配置 | 默认来源 |
| --- | --- |
| `export.*`：palette、颜色、显示范围、布局、输出位置、视频编码及播放速度 | 当前 `config/default.yaml` |
| `simulation/scene/cameras/modalities/force/storage` 等采集、数据处理及存储契约 | 回合保存配置 |
| `--config`、CLI 参数或 Python API 的显式 `cfg` | 最后应用，优先于上述默认来源 |

改显示设置不需要重新采集、重新重建或删除缓存，只需重新 export 到新的输出目录。已经生成的视频不会自动变化，已有输出目录仍受防覆盖保护。导出播放 fps 是当前显示设置，原始采样时间仍来自回合帧时间戳。

全部相对路径固定基于项目根目录，不依赖启动目录。也支持绝对路径。

## 配置与随机化

所有默认参数在 [config/default.yaml](config/default.yaml)，传入 `--config config/my_run.yaml` 即可递归覆盖。不要修改 Python 业务代码中的参数。

例如配置一次采集：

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

摩擦是 MuJoCo 的滑动摩擦系数。显式接触对分别采样桌面–T、桌面–方块、方块–T 和挡板–物体；T 的两个箱体共享同组取值。颜色按对象组从 HSV 范围采样。每回合只采样一次，种子、范围、实际值和完整模型均写入记录。关闭随机化时使用各范围中点。场景、动作、后续目标使用三个独立随机流，模态开关不影响轨迹。

默认加入 6 个可滚动小球、6 个自由刚体方块，球半径 2.5–4 cm、方块边长 5–8 cm。interactive 布局仅保护初始物体轮廓、桌边和杂物间距；约 40% 的物体优先尝试 T→初始目标线段附近 ±12 cm 范围，其余在桌面采样。近路径候选若因初始重叠/局部拥挤而连续失败，转为全桌面候选；总尝试次数耗尽则报错，不减少物体数量。实际候选区域写入 randomization.clutter[].placement_region。`placement: clear` 恢复整条任务通道保护；`enabled: false` 关闭杂物，两者不改变同种子基础任务的初始采样。反馈接近阶段仍绕行杂物，推动阶段和随机探索可产生真实接触，不要求每个回合都发生碰撞。

语义图路径为 `相机名/seg_class`，实例图为 `相机名/seg_instance`；二者都是无损 int32 标签图。语义类别为 table=1、walls=2、target=3、t=4、pusher=5、sphere=6、box=7，背景=0。同类杂物共享语义 ID，每个注册实体拥有独立实例 ID。两种 Seg 可用上述布尔值分别关闭；默认综合视频显示语义与光流，可切回实例。导出清单保存实体、类别及标签色表。

单独补出任意一种分割：

```powershell
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_semantic
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_instance
```

`seg` 仍是同时选择两种分割的联合别名，已有 `seg_class` 存储路径保持兼容。

内置目标标识是贴近桌面的实心圆盘，半径由 `scene.target_radius` 控制（默认 2.5 cm），厚度由 `scene.target_height` 控制（默认 1 mm）。目标颜色继续随机化，禁碰撞，语义和实例 ID 均为 3。新采集使用圆盘，已有回合按照保存的场景资产复原原外观。

如需目标只作为条件元数据，设置下面的开关（默认 false）：

```yaml
scene:
  hide_target: true
```

开启后，在线采集、元数据补齐、reconstruct、单回合/批量 export、紧凑包、NPY/PNG 及组合/独立视频都使用隐藏目标的场景。RGB、Depth、语义/实例 Seg、几何光流和深度基准中不出现目标标识；其位置露出后方真实场景。目标坐标、目标切换事件、实体和模型属性仍保存为元数据；物理、控制和目标判定不变。外部 RecordSession 若 task 含 goal，会自动补入 event.goal；外部标识通过注册实体的 class_name=target、role=target 或 body 名 target 识别，未注册子 body 继承所属实体。

hide_target 会影响实际数据生成，重建/导出读取回合保存值；缺少该字段的旧回合按 false 兼容。调整当前默认配置用于后续采集。已有数据需要显式传入同样的 YAML，例如保存为 hide-target.yaml：

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli export $episode --config hide-target.yaml --output output/exports/hidden-target
# 批量导出同样接受 --config
.\.venv\Scripts\python.exe -m src.cli export output/datasets --config hide-target.yaml --output output/exports/hidden-dataset
```

切换该参数会使相机模态及光流的旧记录/缓存不再适用，自动按新场景重新生成，避免目标从已有数据泄露。原文件只读，输出到新文件/目录；导出 manifest.hide_target 记录实际策略。需要恢复显示时可显式覆盖 false。

## 必存记录与重建

即使关闭全部模态，也保留每个输出帧的完整 integration state、`qacc`、`qacc_warmstart`、实体运动、原始接触位置/力/力矩及模型属性变更。物理与输出频率以当前配置为准，只保存输出帧。

重建直接恢复各输出帧，不通过动作重跑轨迹。图像和力图已存在时直接使用；缺失时才计算。加速度和原始接触力直接读取记录，不从 `F=ma` 反推。精确一致性验证针对相同 MuJoCo 版本及本机渲染后端，不承诺跨 GPU/驱动的像素逐位一致，也不恢复未采样的帧间过程。

稠密力图为**穿透权重与求解器合力约束的估计**：每格保存法向和两路切向力，单位 N，接触区域有稠密分布；局部值不是独立弹性传感单元的物理解。详细定义见 [架构与数据契约](Doc/架构与数据契约.md)。

`reconstruct` 默认生成原回合同目录下的 `原文件名.derived-参数哈希.h5`，之后 `export 原回合 --preview-only` 会自动复用其中匹配的帧和模态。重复同参数重建会直接返回已完成结果。只重建部分帧时，其余帧仍需计算。改变原文件、相机或力参数会使对应缓存失效。

若重建时指定了自定义输出位置，使用 `export 原回合 --derived 自定义派生文件.h5 --preview-only` 显式复用。新的统一格式补齐结果也可直接作为回合输入，旧版只含模态的派生缓存仍不能作为原始场景输入。export 和 reconstruct 保持源文件只读，不自动向源回合写入模态。抽帧结果保留源帧号及累计模型补丁，两种读取器均支持；若未保存相邻源帧且缺少对应光流，不会把跳帧位移冒充相邻帧光流。

当前经典渲染器使用 OpenGL，不要求 CUDA；力场估计为 NumPy CPU 计算，视频编码使用 CPU libx264。仅需要预览时应使用 `--preview-only`；默认完整导出额外写紧凑数值包，NPY 兼容模式才展开 NPY 和 PNG。实测瓶颈与前后对比见 [重建与导出性能](Doc/重建与导出性能.md)。

## 外部 Python 程序

场景工厂返回 `src.scene.SceneSpec`，控制器工厂返回具有 `choose(model, data, task)` 的对象。通过 `module:factory` 配置接入；独立程序也可调用 `src.recording.RecordSession` 逐帧提交数据。

```powershell
.\.venv\Scripts\python.exe -m scripts.external_example
```

示例包含外部场景工厂和状态式控制器。自定义任务通过 `task.action_adapter`、`task.metrics_adapter` 声明动作和终止指标；非 Push T 任务需要自己的控制器。自定义网格的稠密力估计需要距离采样插件，视觉重建使用已保存的 MJB，不依赖原场景工厂。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.benchmark --count 20 --output output/benchmark.json
.\.venv\Scripts\python.exe tools/check_index.py
git diff --check
```

当前验收、已知限制和样例路径见 [验收记录](Doc/验收记录.md)。文件职责索引见 [Doc/Index.md](Doc/Index.md)。

## 致谢

本项目的 3DWS 世界模型基于哥伦比亚大学研究人员及其合作者在论文《[Hybrid Particle-Voxel Dynamics for Multimodal 3D World Simulation](https://arxiv.org/abs/2611.04492)》中提出的 [3D World Simulator](https://jwang771.github.io/3dworldsimulator/)。
