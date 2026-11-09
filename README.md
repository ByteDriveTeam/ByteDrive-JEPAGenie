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
$episode = (Get-ChildItem output\datasets\*.h5 | Where-Object Name -notlike '*.derived-*' | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
.\.venv\Scripts\python.exe -m src.cli inspect $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only
.\.venv\Scripts\python.exe -m src.cli export $episode --frames 0,30,60 --no-video --output output/numeric-example
```

`export` 默认导出全部原始数值、PNG 和组合视频，展开后的 `.npy` 文件占用会明显大于压缩数据集。`--preview-only` 只生成视频和清单；组合模式另有三张综合预览。选择不连续帧时，各视频按同一选择顺序播放，原始帧号/时间保存在清单中，组合画面另有时间标题。

## 可视化和独立模态视频

组合布局将 RGB 和 Depth 各以 512×512 放在上方，原来各为 256×256，显示面积各增加到 4 倍；下方紧凑排列语义/实例 Seg、桌面力及四侧力图。标题放在大图外，相机位置、视场角、取景及原始帧均保持不变。主图宽度可通过 `export.layout.main_width` 调整。

```powershell
# 各模态各自输出视频，不组合；$episode 为上面的原始回合路径
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --output output/exports/separate

# 仅输出 RGB、Depth 和两种 Seg；不会计算/导出不需要的力视频
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --modalities rgb,depth,seg_semantic,seg_instance --output output/exports/cameras

# 同时生成组合视频和各独立视频
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode both --output output/exports/both
```

将输入改为数据集目录即可批量导出，使用 `--output` 指定目标目录：

```powershell
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/exports/batch --preview-only --video-mode separate
```

程序递归查找 `.h5` / `.hdf5` 原始回合，按“相对子目录 / 源文件名去掉扩展名”组织输出。例如 `datasets/episode_a.h5` 写入 `batch/episode_a/`，`datasets/group_b/episode_a.h5` 写入 `batch/group_b/episode_a/`。每个回合目录内仍有自己的 `manifest.json` 和 `videos/`，无需手动设置每个输出路径。目标目录可以位于数据集内部，扫描时会排除该输出子树。

批量模式同样支持 `--config`、`--frames`、`--modalities`、`--no-video` 及三种视频模式；其中帧选择独立应用到每个回合，负数相对各自末帧计算。每个回合独立读取保存的数据参数，显示读取当前默认值，显式配置最后覆盖；不会把首个回合的相机参数用于其他回合。同目录的匹配派生缓存自动复用，缓存文件（包括改名后的缓存）、未完成记录及其他格式的 HDF5 不参与导出；批量模式不接受单回合专用的 `--derived` 列表。

终端显示逐回合进度，目标根目录的 `batch_manifest.json` 记录输入/输出映射、成功数、跳过原因及失败详情。单个损坏文件、缺失资产、帧号越界或输出冲突不会中断后续回合，但存在任何失败时 CLI 最终返回非零退出码。已有回合输出拒绝覆盖；调整配置后请使用新的目标目录。再次执行时只更新根目录的批次清单，不会覆盖已有回合清单或视频。源目录无可处理文件及输出路径映射冲突在开始导出前报错。

独立相机视频位于 `videos/overhead/rgb.mp4`、`depth.mp4`、`seg_semantic.mp4`、`seg_instance.mp4`，使用原始空间分辨率，没有标题、时间或其他模态覆盖。每个力面分别输出 `videos/force/<面名>/fn.mp4`、`fu.mp4`、`fv.mp4`，保留各力图的原始空间分辨率。默认场景一共有 19 个独立视频，`both` 再加 1 个组合视频；所有视频帧数/顺序一致。

Depth 默认采用连续彩色色带 spectrum：由远到近经过蓝紫、蓝青、青绿和黄色，在配置的 RGB 色点间逐像素插值。首帧有效深度范围两端各留 2 cm 余量，gamma=1.0，避免颜色过度饱和。同一相机整段视频保持范围和色带不变，球面、斜面上的连续深度变化不会逐帧重新拉伸。画面不添加色条或标尺；范围、色点、gamma、视频尺寸、来源通道与类别表只写入 manifest。对多个回合希望使用同一深度显示映射时，可用 YAML 固定范围，例如：

```yaml
export:
  depth_range_m: [1.20, 1.32]
  depth_display: {mode: fixed, gamma: 1.0, near_bright: true, palette: spectrum}
```

保存为配置文件后传入 `export --config <文件.yaml>` 可进行本次显式覆盖。平时直接修改当前 `config/default.yaml` 的 `export` 节即可影响下一次导出，回合中保存的旧 palette 不再覆盖它。`color_stops` 可定制 spectrum 色带；`palette: gray` 为灰阶，`palette: heatmap` 为原热力映射。`padding_m` 越大对比越柔和。布局和调色设置不会使原始图像重建缓存失效。独立视频使用 H.264 yuv444p；Depth 视频是归一化显示图、Seg 视频是标签伪彩图。训练若需要米制深度、精确整数标签或力值，请使用原始 HDF5 或完整导出的 NPY，显示增强不修改这些原值。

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

即使关闭全部模态，也保留每个输出帧的完整 integration state、`qacc`、`qacc_warmstart`、实体运动、原始接触位置/力/力矩及模型属性变更。物理与输出频率以当前配置为准，只保存输出帧。

重建直接恢复各输出帧，不通过动作重跑轨迹。图像和力图已存在时直接使用；缺失时才计算。加速度和原始接触力直接读取记录，不从 `F=ma` 反推。精确一致性验证针对相同 MuJoCo 版本及本机渲染后端，不承诺跨 GPU/驱动的像素逐位一致，也不恢复未采样的帧间过程。

稠密力图为**穿透权重与求解器合力约束的估计**：每格保存法向和两路切向力，单位 N，接触区域有稠密分布；局部值不是独立弹性传感单元的物理解。详细定义见 [架构与数据契约](Doc/架构与数据契约.md)。

`reconstruct` 默认生成原回合同目录下的 `原文件名.derived-参数哈希.h5`，之后 `export 原回合 --preview-only` 会自动复用其中匹配的帧和模态。重复同参数重建会直接返回已完成结果。只重建部分帧时，其余帧仍需计算。改变原文件、相机或力参数会使对应缓存失效。

若重建时指定了自定义输出位置，使用 `export 原回合 --derived 自定义派生文件.h5 --preview-only` 显式复用。输入仍是原始回合，不要把派生文件作为原回合传入。`export` 保持原始数据只读，不自动向原回合写入模态。

当前经典渲染器使用 OpenGL，不要求 CUDA；力场估计为 NumPy CPU 计算，视频编码使用 CPU libx264。仅需要预览时应使用 `--preview-only`，默认完整导出还会展开全部 NPY 和 PNG。实测瓶颈与前后对比见 [重建与导出性能](Doc/重建与导出性能.md)。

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
