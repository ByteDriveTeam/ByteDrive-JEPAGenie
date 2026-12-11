# 导出数值与视频

[文档索引](../../README.zh-CN.md) · [English](export.md)

`export` 默认生成紧凑数值包 `arrays.h5`、组合视频及清单，不再展开大量 NPY/逐帧 PNG。`--preview-only` 只生成视频和清单；组合模式另有三张综合预览。选择不连续帧时，各视频按同一选择顺序播放，原始帧号/时间保存在清单中，组合画面另有时间标题。

```powershell
$episode = 'path/to/push-t-episode.h5'  # 改为原始回合路径
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only
.\.venv\Scripts\python.exe -m src.cli export $episode --frames 0,30,60 --no-video --output output/numeric-example
```

## 数值导出

```powershell
# 支持单回合或数据集目录；只导出压缩深度、光流、掩码及无损物理记录
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/compact --no-video --modalities depth,flow

# 兼容原来的逐帧 NPY/PNG；both 同时写两种格式，适合数值比较
.\.venv\Scripts\python.exe -m src.cli export $episode --output output/npy --array-format npy --no-video
```

纯 compact 数值导出且关闭视频时跳过显示图。同设置归档直接校验并复用模态、物理和基准载荷，无需先解码或创建仿真资源；自动深度显示范围只读取每台相机首帧深度/掩码及其引用基准，fixed 范围连这一步也跳过。缺失模态只量化一次，编码复用整数码；同精度改变包表示也从整数码转码，不先还原浮点再量化。帧读取和基准准备避免重复恢复，物理字段按需加载，长回合光流补写按源帧号直接定位。输出继续使用 schema_version=2 / array_archive_version=3，dtype、单位和精度不变。

[编码、精度与 Python 读取](../data/archives.zh-CN.md)

## Push T 视频

组合布局将 RGB 和 Depth 放在上方作为主图，下方紧凑排列语义 Seg、光流、桌面力及四侧力图，辅助图宽度是主图的一半。默认以光流替换实例显示，原始实例标签保留；可使用 `--instance-view instance` 恢复实例显示，或 `--instance-view both` 同时显示。标题放在大图外，相机位置、视场角、取景及原始帧均保持不变。主图宽度由 `export.layout.main_width` 控制，当前为 256。

```powershell
# 各模态各自输出视频，不组合
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --output output/exports/separate

# 仅输出 RGB、Depth、语义 Seg 和光流；不会计算不需要的力视频
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode separate --modalities rgb,depth,seg_semantic,flow --output output/exports/cameras

# 同时生成组合视频和各独立视频
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --video-mode both --output output/exports/both

# 恢复原实例显示；也可设 both 同时显示实例和光流
.\.venv\Scripts\python.exe -m src.cli export $episode --preview-only --instance-view instance --output output/exports/instances
```

默认独立相机视频位于 `videos/overhead/rgb.mp4`、`depth.mp4`、`seg_semantic.mp4`、`flow.mp4`，使用原始空间分辨率，没有标题、时间或其他模态覆盖。恢复实例显示后输出 `seg_instance.mp4`。每个力面分别输出 `videos/force/<面名>/fn.mp4`、`fu.mp4`、`fv.mp4`，保留各力图的原始空间分辨率。默认场景一共有 19 个独立视频，视频模式 `both` 再加 1 个组合视频；所有视频帧数/顺序一致。显式 `--modalities` 是精确选择：指定 `seg_instance` 会显示实例，指定 `flow` 才生成光流，不额外添加默认模态；`seg` 仍是两种分割的别名。

## 3DWS 视频

```powershell
$world3dEpisode = 'path/to/3dws-episode.h5'  # 改为原始回合路径
.\.venv\Scripts\python.exe -B -m src.cli export $world3dEpisode --output output/world3d-preview --preview-only
```

3D 回合的组合视频显示已采集的相机、彩色点云、四块内侧指腹的稠密接触力图和帧时间。使用 `--modalities robot/finger_contact_field --video-mode separate` 可单独导出 Fn、Fu、Fv，`export.finger_contact_scale_n` 为每格牛顿数的显示满量程。使用 `--modalities point_cloud` 可单独查看点云，`--video-mode both` 可另存各视图。独立点云视图默认是 512×512，由 `export.point_cloud_view_size` 设置。低频相机与深度点云沿用最近采样，并标明源帧号。

3DWS 视频默认按源回合记录频率播放。可在显式传入的 YAML 中设置 `export.video_fps` 改变播放速度。

## 批量导出

将输入改为数据集目录即可批量导出，使用 `--output` 指定目标目录：

```powershell
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/exports/batch --preview-only --video-mode separate
```

程序递归查找 `.h5` / `.hdf5` 原始回合，按“相对子目录 / 源文件名去掉扩展名”组织输出。例如 `datasets/episode_a.h5` 写入 `batch/episode_a/`，`datasets/group_b/episode_a.h5` 写入 `batch/group_b/episode_a/`。每个回合目录内仍有自己的 `manifest.json` 和 `videos/`，无需手动设置每个输出路径。目标目录可以位于数据集内部，扫描时会排除该输出子树。

批量模式同样支持 `--config`、`--frames`、`--modalities`、`--no-video` 及三种视频模式；其中帧选择独立应用到每个回合，负数相对各自末帧计算。每个回合独立读取保存的数据参数，显示读取当前默认值，显式配置最后覆盖；不会把首个回合的相机参数用于其他回合。同目录的匹配派生缓存自动复用，缓存文件（包括改名后的缓存）、未完成记录及其他格式的 HDF5 不参与导出；批量模式不接受单回合专用的 `--derived` 列表。

终端显示逐回合进度，目标根目录的 `batch_manifest.json` 记录输入/输出映射、成功数、跳过原因及失败详情。单个损坏文件、缺失资产、帧号越界或输出冲突不会中断后续回合，但存在任何失败时 CLI 最终返回非零退出码。已有回合输出拒绝覆盖；调整配置后请使用新的目标目录。再次执行时只更新根目录的批次清单，不会覆盖已有回合清单或视频。源目录无可处理文件及输出路径映射冲突在开始导出前报错。

```powershell
.\.venv\Scripts\python.exe -m src.cli export output/datasets --output output/parallel-export --no-video --workers 2
```

## 光流、标签与深度颜色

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

[光流数值语义](../data/archives.zh-CN.md)

## 配置优先级

导出时配置按职责选择来源：

| 配置 | 默认来源 |
| --- | --- |
| `export.*`：palette、颜色、显示范围、布局、输出位置、视频编码及播放速度 | 当前 `config/default.yaml` |
| `simulation/scene/cameras/modalities/force/storage` 等采集、数据处理及存储契约 | 回合保存配置 |
| `--config`、CLI 参数或 Python API 的显式 `cfg` | 最后应用，优先于上述默认来源 |

改显示设置不需要重新采集、重新重建或删除缓存，只需重新 export 到新的输出目录。已经生成的视频不会自动变化，已有输出目录仍受防覆盖保护。Push T 的播放帧率来自当前显示设置，原始采样时间仍来自回合帧时间戳。

全部相对路径固定基于项目根目录，不依赖启动目录。也支持绝对路径。
