# 数值导出与可视化契约

[架构与数据契约索引](../架构与数据契约.md)

## 紧凑数值导出契约

scene.hide_target 同样参与渲染缓存参数匹配；相机标定相同但目标可见性不同，不能复用旧的图像或光流。该参数的显式覆盖按数据生成策略处理，export 的纯布局/色带参数仍不影响缓存。target_is_hidden(cfg) 统一解释保存值与缺字段的历史可见语义。

depth_encoding / flow_encoding 只改变包表示，不改变解码数值；缓存精度匹配忽略这两个字段，允许复用缺字段的旧缓存或同精度其他表示缓存，再由统一写入器按本次指定表示编码。RGB 位宽、深度/光流步长及其他原匹配约束不放宽，不为改变压缩方式重复渲染。

所有新在线回合、离线补齐回合和紧凑导出统一为 schema_version=2 / array_archive_version=3，共用编码器、字段和读取器；位宽与生成来源不改变版本。旧 schema 1 回合、array_archive 1/2 数值包及旧派生缓存保留读取兼容，已有文件不改写。旧回合通过 export 或 reconstruct 另存新格式。storage.numeric_export 保存 format=compact/npy/both、rgb_bits、depth_step_m、flow_step_px、depth_encoding、flow_encoding、baseline_classes、compression_level；format 只控制可视化导出产物，不关闭在线紧凑编码。按数据配置使用回合保存值；旧记录缺失新增节、rgb_bits 或固定编码方式时只补相应默认，最后应用显式覆盖。解码只读取包内参数，不重解释已保存的旧无损 RGB。

`ArrayArchiveWriter.write(index,arrays,physics,metadata,baselines=None)` 为共享底层接口。episode 模式按源帧号在内存累积，退出上下文时构建完整内存 HDF5 镜像并一次应用层写盘。默认在收尾时量化和编码。`collect-3d` 使用 `encode_during_capture=True`，无深度基准依赖的帧由有界线程池提前编码为同格式内存载荷，此期间 HDF5 仍未打开。stream 模式即时编码。`add_arrays` 支持延迟补入前一帧光流。共享基准在内存按内容去重。文件包含 `frames/<源帧号>/arrays/<原模态名>`、`physics/<原字段>` 和 `metadata`。`baselines/<内容哈希>` 保存共享量化基准，`description` 保存场景说明，`assets/bundle` 内嵌完整模型 ZIP，根属性保存配置和来源。3D 回合仅在 HDF5 内保存资产包，可直接移动单个 HDF5。`ArrayArchiveReader` 提供 `indices`、`settings`、`description`、`array_names`、`array`、`physics` 和 `metadata`。`EpisodeReader` 使用相同编码器解码、校验并恢复原场景。相对路径固定基于项目根目录。可捕获异常会尝试保存 `completed=false` 的前缀。正常收尾的全部步骤完成后原子发布正式文件。已有包拒绝覆盖。

在线采集和离线补齐均对 RGB/深度/光流应用同一量化与基准/稀疏编码；分割、力值、物理状态、加速度和接触记录无损，完整 MJB/MJCF 资产内嵌。仅元数据回合只是缺少模态数组，补齐后仍是同一格式，无需为训练再转一种格式。相同场景与参数下在线和离线的解码数组及编码载荷一致；来源、采样开关、计时和缓存身份可以不同，不保证整个 HDF5 文件逐字节相同。重复导出相同精度不叠加量化损失；不引入跨帧差分编码。视频与 npy 兼容导出仍独立生成。

CameraSuite.depth_baselines 与 FrameResolver.depth_baselines 按本帧精确模型、相机生成仅含 baseline_classes（默认 table/walls）的深度。基准类别通过注册实体类别及子 body 继承确定；临时几何分组在 finally 中恢复，不修改原模态。按基准几何的姿态/尺寸/颜色及完整相机标定识别最近缓存，相机或基准变化时重新生成。包内再按量化基准内容哈希共享，所以静态相机/桌面/挡板通常整回合只存一份；多相机、倾斜、相机/基准运动均使用对应版本。缺少基准类别时仍可按绝对量化深度编码。

深度先分别计算 Q=round(depth/step)、B=round(baseline/step)，只编码 Q-B；无效像素残差设零，独立 NaN 掩码恢复。解码 (B+delta)*step，避免基准和残差各自量化造成误差叠加。光流编码 round(flow/step)，零运动及半步以内的小噪声归零；flow_valid 与 flow_visible 不合并、不丢弃。depth_encoding 和 flow_encoding 均默认 runs，来自 storage.numeric_export，保存为数据处理设置；光流两通道共享逐像素区段。缺字段的旧配置只补对应默认，不覆盖已保存选择。每个量化数组只按指定表示构建并压缩一个包，不试压候选；dense/coo/runs 均可显式选择，解码仍兼容原三种模式。固定高压缩率方案不保证每个特殊数组都为最小包。整型按值域选择 int8/16/32/64，超安全量化范围或含 Inf 时回退整个数组的浮点无损编码，不截断。

每个数据集为自描述二进制包：JGA1 魔数、JSON 长度、CRC32、JSON 头及 zlib 数据。JSON 头含 version、原 shape/dtype、编码 mode、精度、整数类型、基准引用、NaN 掩码与各字节段偏移。编码先按字节重排提高压缩率；bool 用 packbits。读取时 CRC32 覆盖头和压缩载荷，zlib 解压后恢复结构。深度/光流量化和其他既有编码使用包版本 1；新增 RGB mode=rgb_uniform 使用包版本 2，保存 rgb_bits 和量化/还原公式。默认 rgb_bits=6：q=round(x×63/255)，x'=round(q×255/63)，量化码 uint8 再 zlib 压缩，输出恢复为 uint8 H×W×3；所有原 8-bit 通道值误差最大 2，不做空间滤波、色度降采样或抖动，保留可见条带。rgb_bits=8 走原无损编码；直接调用旧 ArrayArchiveWriter 且未传位宽时仍按无损解释。标签/物理数组/力值/掩码逐位无损；无效 NaN 保持位置。默认深度步长 1e-4 m，对有限值误差约为 5e-5 m 加 float32 舍入；光流步长 1/64 px，逐通道误差约为 1/128 px。各包头冻结精度，不随默认配置变化而重新解释。

compact 数值导出不重复写逐帧 PNG/NPY；npy 保存当前解码值与逐帧 PNG，both 供对照使用。export 的 RGB/Depth/Seg/flow 统一经 FrameResolver.resolve，同帧相机与光流共用未量化几何；不另走原始 FlowResolver 分支。新格式元数据源补齐的光流先按存储步长规范化，再同时提供 NPY、紧凑包与显示，确保与已存光流一致；底层 project_flow / geometry_flow 和直接 FlowResolver 仍保留未量化解析投影接口。已量化的新回合不能通过选择 npy 恢复原始未量化值。--preview-only 不写任何数值包。manifest.numeric_export 保存实际参数、路径、原始数组载荷字节数、完整 HDF5 文件字节数和压缩倍率；视频/PNG 不计入倍率。新文件大小包括内嵌模型资产；倍率不是固定承诺，包含容器和元数据时也可能受帧数与场景复杂度影响。

独立 Push T 的相机由 CameraRenderer 使用 MuJoCo 公开 mjv/mjr/GLContext 接口绘制。Depth 与 Seg 同用 ID 色绘制，mjr_readPixels 在一次调用中读取 RGB ID 和深度缓冲；保留原 reverse-Z、米制换算、object ID/type、翻转和 dtype 约定，并在 finally 恢复场景 flags。全模态每帧只需 RGB 一次及 Depth/Seg 联合一次绘制，另有共享基准绘制；独立 RGB、Depth、任一种 Seg 仅绘制所需模态，力图不创建相机。语义、实例与光流几何 ID 共用该分割结果；光流复用同帧未量化 Depth/Seg，补齐时的相邻帧几何快照也用于下一帧模态。仅采光流时内部依赖的 Depth/ID 不写入数据。采集、重建和 export 都通过 CameraSuite 使用同一实现。可选投影缓存要求相机标定、几何位姿/尺寸、像素几何 ID 和深度精确匹配，复用之前实际计算的 float64 投影，不将微小运动近似为零。尺寸、相机或几何变化时失效，下一帧的遮挡/可见性仍重新计算。缓存只保留每台相机的最近投影图，几何快照也有固定数量上限。力图对有效区域叠加，仍按完整权重图的原求和顺序归一化；静态传感面的世界网格按位姿精确匹配复用。

## 可视化与独立视频契约

纯 compact、无视频导出不构建显示图。write_encoded 或延迟数组映射可直接复用原包及基准，验证 CRC32/版本并重写本次源帧选择、累计 patch、来源及资产头，不解码数组、不创建仿真资源。自动显示范围仅解码每台相机首帧深度/掩码及引用基准；fixed 范围不解码。同精度转码保留整数值，不做浮点往返；改变精度才重新量化。缓存兼容只比较数据生成参数与 RGB/深度/光流精度，压缩级别、基准类别、包表示和输出格式不强制重新渲染；写包仍遵循本次设置。NPY/PNG 和视频按需物化数组，格式版本及源文件只读约束不变。

ArrayArchiveReader 的 metadata 只缓存最近两帧并返回独立副本，index_set 支持稀疏帧成员查询。episode 光流回填使用源帧号到缓冲位置映射，不假定源帧连续。EpisodeReader.frame 默认仍返回普通 dict 与可写 ndarray；内部 lazy=True 模式使用按需物化的只读视图。FrameResolver 默认输出仍为普通数组字典，last_frame 被访问时物化完整普通 dict；只读取模态不提前解码五组物理字段。归档显式使用 lazy=True 保留载荷/整数码引用，写入器复制并拥有引用内容后才关闭源文件。仿真资源只在缺失生成或显式访问时创建，prepare_baselines 在相邻状态改变前准备当前基准。

光流复用像素偏移网格与有界工作区，仍保持乘除顺序和精确匹配条件；几何有效性及投影缓存不替代逐帧遮挡检查。输出数组不与内部工作区共享可变存储。力图只在高斯截断包围区域计算退化核，复用一次全图权重归约结果，不改变原归一化/加法顺序；无接触面返回独立零图与零诊断。保留必需的密集输出和一次完整归约，避免改变数据结构或浮点结果。

- 标签着色使用固定公式：ID 0 为黑色；其他 ID 取 HSV((id×0.618033988749895) mod 1, 0.75, 0.95)，转 RGB×255 后四舍五入。语义按 class_id，实例按 entity id，不读取物体随机外观。内置类别为背景 0、table 1、walls 2、target 3、t 4、pusher 5、sphere 6、box 7；对应 RGB 分别为 (0,0,0)、(61,114,242)、(167,242,61)、(242,61,220)、(61,242,212)、(242,159,61)、(106,61,242)、(68,242,61)。实例中全部挡板是一个注册实体；默认杂物球 6–11、方块 12–17 按创建顺序分配，外观与这些编号不存在跨回合固定关系。manifest.label_coloring 写入规则及两套 RGB 色表，外部场景按自身实体定义扩展。
- 默认综合和独立视频使用光流替代实例显示；完整数值导出仍保存无损 seg_instance（默认在 arrays.h5 中，npy 模式为 NPY）。export.instance_view 或 --instance-view 选择 flow/instance/both；显式 --modalities 精确控制显示/导出的模态，不自动添加未选择的光流或实例。
- `FlowResolver(resolver).resolve(index)`：优先复用已记录或有效缓存的光流，缺失时复用最多两个几何快照，返回 flow/flow_valid/flow_visible 数组及源帧配对、实际时间间隔和当前标定。在线、reconstruct 和 export 共用 geometry_flow；采集由 modalities.flow.enabled/every 独立控制，等待下一记录帧后补入前一帧光流。`project_flow(current,following,camera)` 将当前像素深度反投影到世界、转换为该 geom 局部坐标，再由下一帧 geom 姿态和相机重新投影。几何快照从精确状态生成未量化深度，避免已存深度量化影响离线一致性。采用逐 geom 而非仅实体质心，支持子 body 关节与相机运动。尺寸发生变化的 geom 不生成刚性对应，非 geom 表面无有效 ID。
- flow 为 float32 H×W×2，通道 du 向右、dv 向下，单位 pixels/recorded_frame_interval；源索引 i 始终对应 i+1，独立于导出抽帧顺序与播放 fps。末帧没有下一帧，全部 NaN、两个掩码 False；其他无效几何对应也是 NaN。flow_valid 是几何投影可计算性；遮挡/出画仍可有有效位移，flow_visible 按下一帧最近像素几何 ID 及深度一致性近似判断，深度容差为一个像素的世界尺度加 1e-5 m。位移、有效性与可见性不混淆。新增光流数组来源为 geometry，其他原模态仍按 recorded/cached/reconstructed 标注。
- 光流色相为 atan2(-dv,du)/(2π) mod 1，饱和度为 clip(norm(flow)/export.flow_display.max_displacement_px,0,1)，亮度为 1；右移红色、静止白色、无效黑色，尺度整段固定，默认 12 px。mask 和实际位移不因显示色带/尺度改变。manifest.flow 与每帧 flow_pair 保存约定、i→i+1 和 dt_s；独立 flow 视频保存通道、单位及掩码名称。原模态缓存可复用，但旧缓存不含逐几何 ID，新增光流须补充该渲染和投影；instance 显示模式仍保持原模态缓存零重建复用。

- 当前组合主图 RGB/Depth 宽度由 export.layout.main_width=256 控制，辅助图为主图一半宽度，四侧法向力组成一个辅助块。标题在主图之外；原相机和源图像均不裁剪。
- Depth 显示使用固定、逐相机范围。auto 从首个导出帧的有效深度百分位确定，加 padding 和最小跨度，后续帧不改变；无有效值时使用配置的固定范围。fixed 直接使用 depth_range_m。默认 spectrum 对配置的 color_stops 做连续 RGB 插值，区分蓝紫→蓝青→青绿→黄，保留连续表面渐变；两端 padding 各 0.02 m、gamma=1.0。gray 和原 heatmap 仍可选择。无效像素为黑色，near_bright 决定颜色映射方向，gamma 作用于归一化显示值。画面不额外显示色条或标尺，颜色和数值范围整段固定。
- Depth 解码后仍为 float32 米制数组，数值精度由存储量化配置决定；int32 Seg 和 float32 三通道力数组无损。显示映射仅用于 PNG/视频，不修改数值。独立视频无标题覆盖，不改变源空间分辨率；yuv444p 支持奇数尺寸，仍属于有损显示编码。
- separate 默认输出每台相机 RGB、Depth、语义 Seg 和光流各一条视频，实例可按显示设置或显式模态选择恢复。每个力面分别输出 Fn/Fu/Fv 三条视频，Fn 为固定 0..scale 色标，切向为固定 -scale..scale 红/蓝映射。两种视频模式均复用同一帧数组，both 不重复重建。
- manifest.videos 包含各文件相对路径、尺寸、fps、编码、源数组/通道与表示方法；manifest.depth_display 包含 gamma、方向与逐相机 ranges_m。frames 列表是所有独立视频共同的原始帧号/时间顺序，不连续选择也不插帧。

新 schema 2 回合内嵌资产包；外部复杂距离采样插件仍需在重建环境可导入。外部场景工厂本身不需要再次运行。格式不兼容时提升 schema_version，不能覆盖旧数据。

[HDF5 回合字段与写入](episode-format.md) · [3DWS 视频与源帧](world3d-modalities.md#预览与源帧) · [导出命令](../usage/export.zh-CN.md)
