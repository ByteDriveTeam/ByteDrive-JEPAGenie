# 采集、重建与导出 Python 接口

[架构与数据契约索引](../架构与数据契约.md)

## 公共 Python 接口

- `load_config(path=None, overrides=None)`：统一加载及校验。`merge_config(base, override)`：在历史配置上覆盖。`load_export_config(recorded, overrides=None)`：采集/处理/存储参数读保存值，整个 export 节读当前默认值，最后应用显式覆盖；不将当前相机/物理/场景默认值注入历史记录。
- `SceneSpec(xml, entities, surfaces, task, assets, randomization, sampler_plugin)`：外部场景定义。资源以 bytes 字典提供，不依赖 CWD。
- 场景工厂 `(cfg,rng) -> SceneSpec`；控制器工厂 `(cfg,rng) -> controller`，控制器提供 `choose(model,data,task) -> str`。
- 自定义任务的 `task.action_adapter` 指向 `(model,data,task,action)`，`task.metrics_adapter` 指向 `(model,data,task) -> {distance,speed,...}`。
- `RecordSession(path,cfg,spec,model,seed)`：上下文内调用 `record(data,action,terminal=False,event=None)`，结束时 `finish(status,metrics=None,executor=None)`；默认同步发布，可显式传执行器并等待返回 Future。异常保留标记为未完成的 partial 文件。
- `EpisodeReader(path, *, allow_world3d_render_upgrade=False)`：frame、modality、modality_names、model、patches；只读取 committed_frames。
- `FrameResolver(reader, cfg=None, derived_paths=None, *, world3d_rgb_backend=None).resolve(index, names=None)`：返回数组字典、逐数组来源、力诊断；先读原记录，再读有效派生缓存，最后才重建。来源为 recorded/cached/reconstructed。names=None 表示全部模态，空集合表示只读帧元数据。`last_frame` 为最近解析的源帧，`flow_pair` 为本次请求的光流配对；连续重建共用两个几何快照，不为读取配对元数据重复渲染。初始化时保留基线模型数组并复用 MjData，随机访问仍恢复正确的模型属性和惯性常量。`geometry(index)` 返回未量化深度/有效性/逐几何 ID、几何姿态与尺寸、相机标定和源帧索引/时间，不依赖缓存命中后的内部 MjData 状态。`scene_patch(index)` 返回累计模型变更及显式相机覆盖，用于独立输出再次重渲染；相机分辨率按有效配置初始化渲染缓冲。缺失模态按有效精度生成，已保存模态不能通过改为更细精度恢复丢失信息。
- `reconstruct(path, output=None, cfg=None, names=None, indices=None, *, rgb_backend=None)`：同一紧凑格式的补齐回合，附加派生来源与参数哈希；不覆盖原记录。同参数、同源且完成的目标直接复用。输出带完整场景资产和所选帧的累计模型补丁，也可作为 EpisodeReader 输入。相机覆盖仅针对场景中已有相机，改变姿态/视角/尺寸后重新生成图像并保存新标定。
- `export_episode(...,derived_paths=None,cfg=None,video_mode=None,modalities=None,instance_view=None,array_format=None)`：默认同一紧凑格式的 arrays.h5 及 MP4；array_format 为 compact/npy/both，npy 输出解码值的逐帧 NPY/PNG，both 两者都保存，不能恢复先前量化丢弃的信息。默认自动发现同目录标准命名派生文件，自定义位置可通过该参数或 CLI --derived 指定。video_mode 为 combined/separate/both；instance_view 为 flow/instance/both。默认替换实例显示但保留实例数值；显式 modalities 精确选择模态，flow 与 seg_instance 可分别请求。默认由保存的数据配置和当前 export 默认值组成有效配置，cfg 是最后应用的显式覆盖。RGB/深度/光流按数值配置量化，其他数组无损；显示视频不作为精确数值真值。
- `export_dataset(directory,output,indices=None,video=None,save_arrays=True,cfg=None,video_mode=None,modalities=None,progress=print,instance_view=None,array_format=None,workers=None)`：从 vis 包公开导出；递归扫描原始回合，默认使用一个进程，`workers` 可覆盖 `export.episode_workers`，支持光流、实例显示和数值格式选择，返回批次清单字典。CLI export 自动识别文件/目录；目录模式要求 --output，--config 原样作为显式覆盖传给每个回合，不使用首个回合的配置作为其他回合基础。目录模式不接受 --derived，各回合仍自动发现匹配缓存。

批量目录映射保持源相对子目录，目标为 `output / source.relative_to(directory).with_suffix('')`；不同子目录的同名回合不会冲突，同一目录中 `.h5` / `.hdf5` 同 stem 会在导出前报错。输入输出不能为同一目录；目标位于输入子目录时排除整个目标子树。根据 HDF5 属性跳过派生缓存（含改名缓存）、非原始回合及未完成记录；`.partial.h5` / `.partial.hdf5` 直接跳过。其他损坏/读取/导出异常记为逐回合失败并继续；无 HDF5 或仅有被排除文件时抛出 FileNotFoundError。批量不会写回源数据，不改变既有存储和单回合导出契约。

批次根目录 `batch_manifest.json` 包含 input/output 绝对路径、completed、exported/failed/skipped 计数、episodes 列表及 skipped_files 列表。episodes 的 source/output 为相对 POSIX 路径，status 为 exported 或 failed，失败项另有带异常类型的 error；skipped_files 记录 source/reason。仅全部待处理回合成功时 completed=true。失败批次 CLI 退出码为 1；路径/参数等前置错误直接报错。已存在的回合清单拒绝覆盖，重跑只更新批次根清单；需保留不同显示版本时应指定新目标目录。

显示配置与数据配置职责分离：export 中的色带、gamma、显示范围、布局、标题、编码、播放 fps 和输出目录均读取当前默认 YAML；相机标定、物理参数、模态分辨率/采样设置、力估计和原始存储格式使用保存值。3DWS 视频默认按回合记录频率播放，可显式覆盖 `export.video_fps`。原始时间戳不随播放帧率改变。回合保存的 export 快照只作为采集时的历史信息，默认不参与显示配置覆盖。修改显示配置后须重新导出新文件，不会自动修改旧视频，也无需删除有效原始数组缓存。

派生缓存保持源文件只读，使用 cache_version、source_bytes、source_mtime_ns、source_frames 属性，与 source/source_bundle 验证来源；config 中相机、力估计参数、两种力图分辨率及紧凑编码精度影响缓存兼容，布局、调色和视频编码选项不使原始数组缓存失效。3DWS 缓存还核对有效 RGB 后端和对应渲染设置，当前 `cache_version=2`。独立 Push T 使用 `cache_version=1`。completed 必须为真。旧的无身份信息派生文件不自动复用，未覆盖的帧/模态继续按需重建。原回合有改动或时间戳变化时保守地使缓存失效；默认不覆写不匹配的已有派生目标。新派生文件可独立作为场景输入；旧版仅模态缓存仍依赖源回合，不能直接作为 EpisodeReader 输入。批量扫描通过来源和参数属性跳过派生缓存，避免重复导出。

[外部程序示例](../usage/python-integration.zh-CN.md) · [重建命令](../usage/reconstruction.zh-CN.md) · [渲染后端](../渲染管线.md)
