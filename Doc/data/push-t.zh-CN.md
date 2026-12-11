# 复杂环境 Push T 数据采集

[文档索引](../../README.zh-CN.md) · [English](push-t.md)

`collect` 采集带可独立运动杂物的 MuJoCo Push T 场景。这条数据管线供 Push T MeanFlow 模型使用。

**Push T 回合预览。** 展示俯视 RGB、深度、语义分割、光流和接触力图。

![带有 T 形推块和桌面障碍物的 Push T 多模态预览](../media/push-t-multimodal.png)

## 开始采集

[准备环境](../usage/setup.zh-CN.md)后，在项目根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --mode feedback
.\.venv\Scripts\python.exe -m src.cli collect --mode random --metadata-only --seed 42 --episodes 5
```

默认写入 `output/datasets/`，每个回合一个统一紧凑 HDF5。新回合内嵌场景资产，单个文件即可移动、读取和重渲染；初始化产生的共享 `assets/<sha256>.zip` 可继续复用。旧版 schema=1 回合仍需随文件保留外部 assets 目录。

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --episodes 4 --workers 2
```

用 `storage.episode_workers` 或 `--workers` 设置独立回合进程数。增加进程数前可查看逐回合缓冲和跨回合重叠的内存说明。[HDF5 归档与内存](archives.zh-CN.md)

[检查与重建](../usage/reconstruction.zh-CN.md) · [导出数值与视频](../usage/export.zh-CN.md) · [MeanFlow 训练](../models/push-t-meanflow.zh-CN.md)

## 场景采样与控制

默认录满 `simulation.duration_s`，到达目标仅记录事件并换目标，不提前结束。`scene.sampling.mode: table` 根据旋转后 T 的真实轮廓和 1.5 cm 边界余量，在整个可放区域采样质心；目标独立采样到同一朝向 T 可放且标识不越界的区域，距当前 T 至少 12 cm，不要求途中无障碍。不存在固定的中心小范围限制：例如 T 朝向为 0° 时，默认质心和目标的可采样 X 约为 [-0.335,0.335]、Y 约为 [-0.282,0.388] m，其他朝向随轮廓变化。推块有 70% 概率优先尝试 T 附近位置，其余在全桌面采样，均检查初始重叠与边界。

默认 `feedback` 按持续动作段混入 25% 概率的随机探索；动作段为 0.2–0.6 s。纯随机模式同样保持动作一小段时间，避免每帧换向导致位移过小。内置 table 场景每 4 s、确认到达目标或发生长期卡滞时切换目标；记录持续到时间上限。切换只移动禁碰撞的目标标识，不重置物体状态。逐帧 `metadata.event` 保存生效目标、目标序号、切换原因和原目标指标，模型位置补丁同步保存标识位置，重建时不会重新抽样。

`controller.push_mode: feedback` 默认先按 A* 绕到目标反方向，再用目标方向和横向误差选择 WASD，不执行内部物理预演；`push_alignment_m: 0.02` 控制横向校正尺度。按段随机探索、换目标和物理频率保持原设置。需要原预测策略时设 `push_mode: predictive`，其 `prediction_frames: 5` 可显式减小；预演工作区复用，但每个候选都完整复制当前状态。两种推动策略会产生不同轨迹，历史回合仍按保存状态重建；旧记录缺少 push_mode 时保留 predictive 的策略身份。

相关选项都在统一 YAML 中：`simulation.end_on_success: true` 恢复成功后结束；`controller.exploration_probability: 0` 为纯反馈；`controller.action_hold_s: [0,0]` 为逐帧随机动作；`controller.goal_resample_s: 0` 关闭定期切换（持续采集仍会在成功/卡滞后换目标）。`scene.sampling.mode: legacy` 使用原来的 `initial_jitter` / `initial_distance` 中心短路径采样；table 模式不使用这两个旧字段。历史数据始终按保存的模型、配置和补丁重建，不会套用新的布局默认值。

目标切换是已记录的外部场景事件；构建世界模型训练样本时，可将目标及切换事件作为场景上下文。采集结果额外给出 `goals_reached`、`goal_changes` 和 `clutter_contact_frames`，最后一项统计 T/推块与杂物有正法向力的记录帧数。固定时长正常完成的 status 为 duration，单目标模式仍为 success/timeout。外部场景工厂由自身定义目标，不自动套用内置换目标逻辑。

## 配置与随机化

所有默认参数在 [config/default.yaml](../../config/default.yaml)，传入 `--config config/my_run.yaml` 即可递归覆盖。不要修改 Python 业务代码中的参数。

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

用 `seg_semantic` 或 `seg_instance` 可[单独重建分割](../usage/reconstruction.zh-CN.md)，联合别名 `seg` 同时选择两种分割。

## 目标标识可见性

内置目标标识是贴近桌面的实心圆盘，半径由 `scene.target_radius` 控制（默认 2.5 cm），厚度由 `scene.target_height` 控制（默认 1 mm）。目标颜色继续随机化，禁碰撞，语义和实例 ID 均为 3。新采集使用圆盘，已有回合按照保存的场景资产复原原外观。

如需目标只作为条件元数据，设置下面的开关（默认 false）：

```yaml
scene:
  hide_target: true
```

开启后，在线采集、元数据补齐、reconstruct、单回合/批量 export、紧凑包、NPY/PNG 及组合/独立视频都使用隐藏目标的场景。RGB、Depth、语义/实例 Seg、几何光流和深度基准中不出现目标标识；其位置露出后方真实场景。目标坐标、目标切换事件、实体和模型属性仍保存为元数据；物理、控制和目标判定不变。外部 RecordSession 若 task 含 goal，会自动补入 event.goal；外部标识通过注册实体的 class_name=target、role=target 或 body 名 target 识别，未注册子 body 继承所属实体。

hide_target 会影响实际数据生成，重建/导出读取回合保存值；缺少该字段的旧回合按 false 兼容。调整当前默认配置用于后续采集。已有数据需要显式传入同样的 YAML，例如保存为 hide-target.yaml：

```powershell
$episode = 'path/to/push-t-episode.h5'  # 改为原始回合路径
.\.venv\Scripts\python.exe -m src.cli collect --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --config hide-target.yaml
.\.venv\Scripts\python.exe -m src.cli export $episode --config hide-target.yaml --output output/exports/hidden-target
.\.venv\Scripts\python.exe -m src.cli export output/datasets --config hide-target.yaml --output output/exports/hidden-dataset
```

切换该参数会使相机模态及光流的旧记录/缓存不再适用，自动按新场景重新生成，避免目标从已有数据泄露。原文件只读，输出到新文件/目录；导出 manifest.hide_target 记录实际策略。需要恢复显示时可显式覆盖 false。
