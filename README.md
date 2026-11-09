# ByteDrive JEPAGenie

基于 MuJoCo 4.0 的桌面 Push T 多模态数据采集系统。包含随机/反馈 WASD 控制、可碰撞的小球/方块杂物、语义与实例分割、逐回合摩擦和颜色随机化、无损压缩记录、仅元数据采集、按帧重建及离线导出。

## 运行

Windows 上直接使用项目虚拟环境，不需要执行 Activate.ps1。已准备好的环境可以直接运行；新建环境时使用 Python 3.12，并安装 `requirements-lock.txt` 中的版本。

```powershell
.\.venv\Scripts\python.exe -m src.cli collect --mode feedback
.\.venv\Scripts\python.exe -m src.cli collect --mode random --metadata-only --seed 42 --episodes 5
```

默认写入 `output/datasets/`。输出一个回合 HDF5 和共享 `assets/<sha256>.zip`；移动数据时一起移动资产目录。

```powershell
$episode = (Get-ChildItem output\datasets\*.h5 | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
.\.venv\Scripts\python.exe -m src.cli inspect $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --frames 0,30,60
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only
.\.venv\Scripts\python.exe -m src.cli export $episode --frames 0,30,60 --no-video --output output/numeric-example
```

`export` 默认导出全部原始数值、PNG 和视频，展开后的 `.npy` 文件占用会明显大于压缩数据集。`--preview-only` 仅输出综合 MP4、三张综合预览和清单。选择不连续帧时，视频逐帧播放这些选中帧，画面时间戳仍为原始时间。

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
    sphere_count: 3
    box_count: 3
    sphere_radius: [0.018, 0.030]
    box_size: [0.035, 0.060]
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
  seg: {enabled: true, every: 1, semantic: true, instance: true}
  cube_force: {resolution: [64, 64]}
  table_force: {resolution: [256, 256]}
```

摩擦是 MuJoCo 的滑动摩擦系数。显式接触对分别采样桌面–T、桌面–方块、方块–T 和挡板–物体；T 的两个箱体共享同组取值。颜色按对象组从 HSV 范围采样。每回合只采样一次，种子、范围、实际值和完整模型均写入记录。关闭随机化时使用各范围中点。场景随机流和动作随机流彼此独立。

默认加入 3 个可滚动小球、3 个自由刚体小方块。数量、尺寸范围、质量范围、滑动摩擦、HSV 颜色、间距及是否可移动都在 `scene.clutter` 中配置；开启后会避开初始物体、桌边与直接推动通道。布局无法满足间距时明确报错，不会悄悄少放物体。`enabled: false` 恢复基础场景；开启杂物不会改变相同种子下 T/推动方块/目标的初始采样。反馈规划器按杂物实时位置进行绕行。

语义图路径为 `相机名/seg_class`，实例图为 `相机名/seg_instance`；二者都是无损 int32 标签图。语义类别为 table=1、walls=2、target=3、t=4、pusher=5、sphere=6、box=7，背景=0。同类杂物共享语义 ID，每个刚体拥有独立实例 ID。两种 Seg 可用上述布尔值分别关闭；综合视频同时展示它们，导出清单保存实体与类别表。

单独补出任意一种分割：

```powershell
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_semantic
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_instance
```

`seg` 仍是同时选择两种分割的联合别名，已有 `seg_class` 存储路径保持兼容。

## 必存记录与重建

即使关闭全部模态，也保留每个输出帧的完整 integration state、`qacc`、`qacc_warmstart`、实体运动、原始接触位置/力/力矩及模型属性变更。默认仿真 600 Hz、输出 30 Hz，只保存输出帧。

重建直接恢复各输出帧，不通过动作重跑轨迹。图像和力图已存在时直接使用；缺失时才计算。加速度和原始接触力直接读取记录，不从 `F=ma` 反推。精确一致性验证针对相同 MuJoCo 版本及本机渲染后端，不承诺跨 GPU/驱动的像素逐位一致，也不恢复未采样的帧间过程。

稠密力图为**穿透权重与求解器合力约束的估计**：每格保存法向和两路切向力，单位 N，接触区域有稠密分布；局部值不是独立弹性传感单元的物理解。详细定义见 [架构与数据契约](Doc/架构与数据契约.md)。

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
