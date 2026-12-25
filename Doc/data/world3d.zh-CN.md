# 3DWS 双臂数据采集

[文档索引](../../README.zh-CN.md) · [English](world3d.md)

`collect-3d` 使用 ALOHA 2 采集论文附录 C 的装配、叠布、推 T、关盒盖、穿绳和插笔任务。可记录多视角 RGB-D、双臂连续动作、指端接触力和工作区点云。复杂环境 Push T 的采集入口是 `collect`。

**叠布回合预览。** 展示五路 RGB-D、彩色点云和指端接触力面板。

<img src="../media/3dws-cloth-multimodal.png" alt="叠布回合的俯视、前视和腕部 RGB-D 画面，以及点云和指端接触力图" width="480">

## 开始采集

先[准备项目环境](../usage/setup.zh-CN.md)。在项目根目录获取固定版本的 ALOHA 2 资产，再并行采集两项任务。实际进程数最多为本次所选任务数。

```powershell
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git output/3dws-menagerie
git -C output/3dws-menagerie checkout eea4c7431b63da8278b0ff31638e0b0e941cec0e
git -C output/3dws-menagerie sparse-checkout set aloha
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --tasks assembly,cloth --workers 2
```

已有 ALOHA 2 模型可通过 `world3d.robot_assets` 指定。采集默认用 Godot 渲染 RGB，通过 `world3d.godot_executable` 指定安装路径，也可传入 `--rgb-backend opengl`。每次采集在 `world3d.output` 下创建新的 `run_*` 目录，按任务分子目录保存回合。`summary.json` 记录已发布帧数与未达配额，配额未满足时 CLI 返回退出码 2。

[RGB 后端设置](../usage/rendering.zh-CN.md) · [检查与重建](../usage/reconstruction.zh-CN.md) · [导出预览](../usage/export.zh-CN.md)

## 相机、工作区与点云

将下方覆盖项存为 `cloth-random.yaml`，通过 `--config` 传入。任务级配额优先于全局配额，因此本例采集 5 条纯随机叠布回合。[`config/default.yaml`](../../config/default.yaml)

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

默认物理步进为 600 Hz，物理快照和 `robot/` 数组以 50 Hz 记录。默认五路 RGB-D 与深度点云每 5 个记录帧采样一次，常规采样率为 10 Hz。已启用的相机和点云在终止帧也会补采。

顶视使用 512×480，左右固定斜俯视使用 448×480，归档相机名沿用 `front_left` 和 `front_right`。双腕使用 848×480。三路固定相机覆盖完整任务工作区，视锥余量为 3%。RGB 由 Godot 渲染，深度由 MuJoCo OpenGL 渲染。每路可分别覆盖尺寸、间隔、`mount`、位置、朝向和模态，也可新增名称。`modalities: []` 关闭该相机的图像存档。固定相机默认围绕任务框取景，`fit_workspace: false` 使用手动 `lookat` 与 `fovy`；`clip_workspace` 可逐相机控制画面裁剪。[论文相机布置](https://jwang771.github.io/3dworldsimulator/#how-it-works) · [公开数据采集规格](https://github.com/jwang771/3d-world-simulator/blob/main/docs/data.md#datasets)

`world3d.workspace.lower/upper` 设置六项任务共用的世界 XYZ 边界，单位是米，默认在 X/Y 上对称。个别任务可用 `world3d.limits.<任务名>.lower/upper` 覆盖任一侧边界。有效范围决定末端活动边界、固定相机自动取景和点云裁剪。

`world3d.point_cloud.mode` 默认为 `depth`，按 `depth_every` 同步反投影选定相机的 RGB-D。`cameras: []` 使用全部启用图像采集的相机，也可显式指定仅供点云使用的相机。`geometry` 每帧直接采样表面，桌板仅取上表面。`off` 关闭点云。两种采样模式同样使用 `world3d.point_spacing_m` 和 `world3d.max_points`，默认 2.5 mm 和 24,576 点。相机补光可通过 `world3d.light_intensity` 和 `world3d.light_fill` 调节。

逐帧配对的 XYZ/RGB 即可作为点云自编码器输入，允许点云间隔采样。采集预测器数据时，保持 `record_robot_arrays: true`，并在深度模式设 `depth_every: 1`，或使用 `geometry` 模式，使点云与动作命令位于同一记录时间轴。

[自编码器输入](../models/3dws-autoencoder.zh-CN.md) · [预测器输入](../models/3dws-predictor.zh-CN.md)

## 策略分组与配额

在 `world3d.quotas` 设置回合数及 `expert_seconds`、`expert_mixed_seconds` 或 `expert_random_seconds`，也可在 `world3d.limits.<任务>.quotas` 中覆盖。时长按归档首尾帧的仿真时间差累计。两项配额均为零时跳过该组。

四组均在任务成功后结束当前回合。纯专家仅将成功回合计入专家配额，`retries` 控制重试，`failure_limit` 限制另存到 `failure` 组的失败回合数。混合专家、纯随机和专家＋随机保留成功、超时和提前中止前的有效轨迹。只设置回合数时，探索组每个名额尝试一次。启用时长配额时，同时检查回合数和时长目标，连续无进展时按相应策略的重试预算终止。预沉降中止且没有记录帧时，运行报告仍统计原因及未达配额。

混合专家每回合从 `world3d.failure_templates.<任务名>` 抽取一种故障。可设为单元素列表定向采集，例如 `box: [lost_lid_support]`。物理指标确认故障后，记录故障帧与类型，再经过一段随机扰动继续操作。是否触发故障和是否恢复成功分别记录。 [失败模板和判据](../architecture/world3d-collection.md#策略性失败模板)

六项任务的 36 种失败模板全部进入默认抽样池，叠布包含布边滑脱、展开不足和折边错位。

`expert_random` 在专家操作中穿插完整的纯随机策略，包含随机开合夹爪。先执行一个专家段，再执行首个随机段。之后每完成一个专家段，以 `expert_random_probability`（默认 0.25）决定是否插入下一段。每段长 `random_preference_frames` 帧，默认 20 帧。随机段结束后从实时状态重新规划专家操作。首个随机段前结束的回合也归档，`random_frames` 为零。

通过 `world3d.quotas.expert_random` 和 `expert_random_seconds` 启用，两者默认均为零。以下配置只采 3 条专家＋随机回合，可与 `--tasks` 一起使用。

```yaml
world3d:
  quotas: {expert: 0, expert_mixed: 0, random: 0, expert_random: 3}
```

## 初态与双臂动作

`world3d.initial_randomization` 按任务给出初始平移和偏航半幅，并配置道具配色和绳索起拱高度。`world3d.cloth` 控制布料尺寸、未展平褶皱、网格和求解精度，默认平展尺寸为 24×17 cm，通过 `size_m` 设置。叠布专家先尝试展开并沿桌面坐标摆正，再执行折叠。回合的 `randomization.initial_state` 保存实际采样值。`robot/cartesian_action` 保存逐帧双臂动作，`event.action_valid` 区分可执行动作与末帧记录。

所有 3D 任务仅由关节驱动、碰撞和摩擦改变物体状态。两侧内指腹都对同一任务物体施加足够法向载荷时，`event.contact_grasps` 才记录持物。抓空或夹持丢失的专家阶段按时限重试。新回合以 `description.task.grasp_model=contact` 标识，历史回合仍保留其原始模型与轨迹。

3D 任务的末端姿态支持俯仰、偏航和绕工具前向轴的横滚。随机段为两臂分别采样横滚目标。`world3d.max_rotation_rad_s` 限制三轴合成角速度，`world3d.max_joint_target_speed_rad_s` 限制关节位置指令的变化率。关盖用两臂末端的球头接触盒盖，随实测铰链角度扶推。

## 四小时采集预设

两个预设都以 450 Hz 推进物理仿真，以 10 Hz 归档物理状态、彩色点云、双臂动作、末端状态、指腹接触力和五路 RGB、深度、语义分割图像。RGB 由 Godot 渲染，深度和分割由 MuJoCo 生成。

每项所选任务的目标为 4 个仿真小时，其中纯专家成功轨迹 105 分钟、混合专家归档轨迹 120 分钟、专家＋随机归档轨迹 15 分钟。装配、叠布、推 T、关盒盖、穿绳和插笔的单回合上限分别为 45、60、30、40、60、50 个仿真秒。

- 全任务预设默认采集六项任务，目标合计 24 个仿真小时，运行目录位于 `datasets_output/world3d-all-4h/`。可用 `--tasks` 指定单项或以逗号分隔的多项任务。 [全任务预设](../../config/world3d-all-4h.yaml)
- 叠布预设只采集叠布，运行目录位于 `datasets_output/world3d-cloth-4h/`。 [叠布预设](../../config/world3d-cloth-4h.yaml)

```powershell
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-all-4h.yaml
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-all-4h.yaml --tasks assembly,rope
.\.venv\Scripts\python.exe -B -m src.cli collect-3d --config config/world3d-cloth-4h.yaml
```

3DWS 采集使用 `storage.write_mode: episode`。无深度基准依赖的帧在采集期间编码并保存在内存，由 `storage.encoding_workers` 控制编码并发。回合收尾时才构建并写入 HDF5，关闭后原子发布。场景资产内嵌在回合文件中。

[回合归档格式](archives.zh-CN.md) · [架构与数据契约](../architecture/world3d-collection.md)
