# 紧凑 HDF5 回合格式

[架构与数据契约索引](../架构与数据契约.md)

## 写入、发布与兼容

在线 RecordSession / EpisodeWriter、离线 reconstruct 和紧凑 export 共用 ArrayArchiveWriter 和同一数组编码器。独立 Push T 默认使用 `storage.write_mode: episode`：每个 record 只将原始数组和事件的独立副本累积在内存；finish 时建立 core driver 内存 HDF5（backing_store=false）、完成 RGB/深度/光流量化与所有数组压缩，再提取完整镜像，通过一次应用层 write 写入 partial 并原子发布。物理磁盘请求可被操作系统拆分。场景 ZIP 初始化时共享保存一份，同时完整内嵌于新回合的 assets/bundle，移动单个新文件即可恢复模型。数组复制避免调用方复用缓冲污染已采集帧。

`collect-3d` 要求 `episode` 模式。归档写入器对无需深度基准的帧启用有界的采集期间编码，收尾时才构建 HDF5 镜像。3DWS 将场景资产内嵌于回合，无需单独的共享 ZIP；`EpisodeWriter.attach_bundle` 先冻结资产条目并在回合发布建包时才执行 ZIP 压缩，避免为被丢弃的回合浪费压缩开销（归档格式与内容标识不变）。

storage.write_mode=stream 按帧编码和 flush_every 提交，使用完全相同的紧凑结构与精度，变化仅是写入时机。新格式统一 schema_version=2 / array_archive_version=3，与 RGB 位宽或生成来源无关。EpisodeWriter.set_attributes 注册公共回合头；metrics.storage_build_s 表示收尾构建阶段耗时，不含随后镜像写盘。旧 schema_version=1 无损回合、旧独立数值包 1/2 和旧密集派生缓存只读兼容，不覆写旧文件。

storage.encoding_workers 默认 4，控制 Push T 的收尾编码和 3DWS 的采集期间并行编码；每帧数组合并为一个任务，最多保持 2×encoding_workers 个在途帧，并按原帧顺序提交 HDF5。1 为串行，stream 不创建编码池。工作线程只编码，基准准备及 HDF5 数据集/属性操作均由当前回合唯一写入线程执行。完成或异常时回收全部线程，成功仍统一写盘。该参数不改变精度或格式；旧配置缺失时补中央默认，裸 ArrayArchiveWriter 不指定参数不创建线程池。RGB 编解码采用原舍入公式的查表；每台相机复用当前深度基准的量化结果。

storage.episode_workers / export.episode_workers 默认 1，collect 和目录 export 可用 --workers 覆盖。>1 时 spawn 独立回合进程，模型/GL/HDF5 全部在各自进程的主线程创建和关闭；只传递配置、路径、索引，最多 workers 个在途回合。采集多进程替代跨回合线程重叠，每进程只持有一个回合缓冲；种子和结果顺序仍按原回合索引。目录导出继续逐回合隔离失败并按输入顺序生成清单；采集失败停止提交新任务、回收进程并传播异常。内容寻址资产使用独立临时文件并发发布，同内容只保留一个共享 ZIP，正常/异常路径回收临时文件。多进程不会产生额外数据缓存，峰值内存需按回合进程数估算。Windows 外部调用须使用 main 入口保护，默认单进程保留原调用方式。

storage.overlap_episodes 默认 true，仅多回合 episode 采集生效。RecordSession 在主线程补齐末帧光流并关闭相机，将不再修改的独立写入器及统计副本交给单个后台线程；采集线程开始下一回合。后台不访问 MuJoCo 模型/数据或 OpenGL。下一回合收尾前排空上一任务，最多一个后台原始缓冲加一个当前原始缓冲，不排队整个数据集。collect 返回前排空全部任务，异常通过 Future.result 传播，不报告未完成文件为成功。false、单回合或 stream 同步完成；外部 RecordSession 默认同步，其 finish 可显式接收 executor 并返回 Future，由调用方等待发布。3DWS 的单进程任务可跨回合重叠收尾，多进程按任务调度，进程数不超过所选任务数。

可捕获异常会尝试保存 completed=false 的前缀；强制终止或断电时，episode 模式没有当前回合磁盘恢复前缀。内存按未压缩数组估算，例如 512×512 全模态含光流，每个 20 秒/30 Hz 回合约 4.4 GiB 纯模态载荷，另加状态、事件与压缩镜像临时内存；当前相机默认 256×256。这不是峰值 RSS 测量，启用跨回合重叠需为最多两个原始缓冲留出余量。

## 回合头与字段布局

根属性包含 schema_version=2、array_archive_version=3、bundle_id、最终 config、settings（实际编码精度）、实体/顺序、seed、MuJoCo/Python 版本、completed、committed_frames、status、metrics、state_spec 和 state_layout。config.storage.numeric_export 与实际 settings 同步保存。CUDA 回合另记 physics_backend、mujoco_warp_version 和 warp_version。读取保存的帧无需加载模型。跨版本恢复模型使用归档 XML 和资产重新编译并校验积分状态布局。`ArrayArchiveReader` 可直接解码数值。文件的根结构及模态载荷相同，来源配置、采样开关、事件来源和统计值可以不同，不保证两个来源的整文件哈希相同。

| 路径 | 类型与含义 |
| --- | --- |
| frames/<源帧号>/physics/state | 无损压缩包，解码 float64[S] integration state |
| frames/<源帧号>/physics/qacc | 无损 float64[nv]，平移 m/s²、转动 rad/s² |
| frames/<源帧号>/physics/qacc_warmstart | 无损 float64[nv]，输入求解初值 |
| frames/<源帧号>/physics/bodies | 无损 float64[B,19]，实体顺序由 entity_order 指明 |
| frames/<源帧号>/physics/contacts | 无损 float64[C帧,21]，每帧独立接触数组 |
| frames/<源帧号>/arrays/<原模态名> | uint8 编码包，解码保留原 shape/dtype/单位 |
| frames/<源帧号>/metadata | UTF-8 JSON：time、action、terminal、patch、event、calibration、sources、force_diagnostics、flow_pair |
| baselines/<内容哈希> | 共享量化基准深度包 |
| description | 场景实体、传感面、任务、随机化与插件描述 |
| assets/bundle | 内嵌完整 ZIP：MJB、MJCF、资源与场景 JSON，按 bundle_id 校验 |

ArrayArchiveReader.indices 为保存的原始源帧号；EpisodeReader 按位置索引已有帧，frame 同时返回 index（当前位置）和 source_index（源帧号）。抽帧输出每帧带此前累计模型补丁，允许缺失中间帧后仍精确恢复。不存在额外 contact_offsets 或模态 frame_index 数据集，稀疏采样通过该源帧组是否存在模态表达。旧版 schema=1 的这些路径仍由兼容分支读取。

`bodies` 的 19 列依次为：质心位置 xyz、body 姿态四元数 wxyz、质心线速度 xyz、角速度 xyz、质心线加速度 xyz、角加速度 xyz。长度用 m，速度 m/s、rad/s，加速度 m/s²、rad/s²。姿态为 body 正规坐标架方向，质心位置来自惯性原点。

接触 21 列依次为：geom1、geom2、dist、pos[3]、frame[9]、force[3]、torque[3]。ID 在 float64 中精确表示整数；dist 和 pos 单位 m，frame 是三个世界方向轴按行排列，wrench 在此接触坐标系中表达，force 作用于 geom2，geom1 取反。力单位 N，力矩 N·m。

空自由度/空接触数组通过编码包中的 shape/dtype 保存并无损恢复；旧版 empty 组仍兼容。NaN 不允许进入物理元数据。深度无效像素以 NaN 和独立 bool 掩码表示。

模型数组补丁支持几何体位置/姿态/尺寸/颜色/摩擦/接触参数、body 位姿/惯性属性、相机位姿/视角、灯光和显式接触对参数。精确字段清单由 `src.physics.MODEL_FIELDS` 定义。外部程序修改惯性时须先正确刷新模型常量；拓扑和未列入清单的运行时模型修改不属于 v1 接口。任意初始模型属性均由 MJB 保存。

[编码、数值精度与导出](export-format.md) · [时间与物理语义](pipeline.md#时间和物理语义)
