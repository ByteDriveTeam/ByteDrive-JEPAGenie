# 项目文件职责索引

索引包含全部功能文件和交付文档；运行数据、缓存及虚拟环境不纳入索引。

中英文主题文档共用 `Doc/media/` 的 [3DWS 宣传片](media/3dws-promo.mp4)、[封面](media/3dws-promo-cover.jpg)、[叠布多模态预览](media/3dws-cloth-multimodal.png)、[体素占用示例](media/3dws-cloth-voxel-occupancy.png)和 [Push T 多模态预览](media/push-t-multimodal.png)。

- `.gitignore` — 排除环境、缓存、模型权重和运行输出。
- `README.md` — 提供英文文档索引与研究致谢。
- `README.zh-CN.md` — 提供简体中文文档索引与研究致谢。
- `pyproject.toml` — 声明项目打包、可选训练依赖、命令入口与测试发现配置。
- `requirements.txt` — 声明运行依赖范围。
- `requirements-dev.txt` — 声明开发测试依赖。
- `requirements-lock.txt` — 固定验收环境中的精确依赖版本。
- `requirements-cuda.txt` — 锁定可选的 MJWarp 和 Warp CUDA 采集依赖。
- `config/default.yaml` — 集中维护仿真、场景、传感、存储、导出及模型训练默认值。
- `config/world3d-all-4h.yaml` — 为 3DWS 六项任务分别配置 4 仿真小时配额，并以 10 Hz 归档状态、双臂数据、彩色点云和五路 RGB/Depth/Seg。
- `config/world3d-cuda-smoke.yaml` — 配置可并行运行的六项短回合，用于目标 CUDA 主机验收。
- `config/world3d-cloth-4h.yaml` — 使用 Godot 采集叠布的物理状态、彩色点云、10 Hz 五路 RGB/Depth/Seg、双臂动作、末端状态与指腹接触力。
- `config/world3d-train-4h.yaml` — 面向 4 小时 10 Hz 数据的 3DWS 自编码器与预测器 CUDA 训练预设。
- `config/schema.py` — 校验统一配置及跨字段约束，解析双臂任务的共享和局部工作区。
- `config/__init__.py` — 安全加载 YAML（优先 LibYAML），提供递归覆盖、历史回合配置兼容及项目路径解析。
- `src/__init__.py` — 声明采集、世界模型与训练核心包职责。
- `src/execution.py` — 有界调度独立回合进程，传播失败并回收资源，不传递仿真或文件句柄。
- `src/cli.py` — 提供采集、重建、导出、离线统计、训练、验证及潜变量采样入口。
- `src/scene/__init__.py` — 导出场景定义、内置模板和场景加载接口。
- `src/scene/model.py` — 构建带摩擦/颜色随机化、实心目标圆盘的 Push T 及可序列化场景。
- `src/scene/sampling.py` — 按旋转后的真实轮廓采样全桌面 T、目标和无初始重叠的推块。
- `src/scene/clutter.py` — 按交互或清空通道布局放置具有真实碰撞的球体及方块。
- `src/scene/checks/__init__.py` — 导出场景运行检查接口。
- `src/scene/checks/scene_checks.py` — 检查已编译场景的实体、相机、传感面及 ALOHA 资产入口。
- `src/physics/__init__.py` — 导出同步快照、状态恢复、属性追踪及批量步进接口。
- `src/physics/snapshot.py` — 生成积分状态布局，记录同一时刻的状态、加速度、实体运动与接触结果。
- `src/physics/batch.py` — 在采样边界驱动采集协程并管理批次生命周期。
- `src/physics/cuda.py` — 用 MJWarp 运行同构环境批次和独立 CUDA 流。
- `src/control/__init__.py` — 导出动作、任务指标及控制器接口。
- `src/control/policy.py` — 实现默认几何反馈、可选预测推动、持续随机 WASD 及按动作段混合探索。
- `src/sensors/__init__.py` — 导出相机模态、联合渲染、稠密力估计和指端接触力接口。
- `src/sensors/camera.py` — 生成对齐相机模态、标定和深度基准，复用同尺寸离屏资源与固定机位裁剪光线。
- `src/sensors/contact.py` — 将当帧求解的碰撞力按指端汇总为法向载荷和世界系合力。
- `src/sensors/rendering.py` — 使用公开 OpenGL 接口联合绘制和读回 Depth/Seg，兼容独立相机模态。
- `src/sensors/force.py` — 生成合力约束的稠密力图，包含两臂内指腹及柔体接触点核估计。
- `src/recording/__init__.py` — 导出完整采集流程和外部记录会话。
- `src/recording/collector.py` — 协调持续采集、目标事件、CPU 回合调度和 CUDA 批量步进。
- `src/world3d/__init__.py` — 导出 ALOHA 双臂点云数据采集入口。
- `src/world3d/collector.py` — 调度 CPU 或 CUDA 多任务采集并按配额发布双臂、多模态回合。
- `src/world3d/scene.py` — 组装并随机化 ALOHA 任务初态、按工作区八角点取景的相机和环境光。
- `src/world3d/control.py` — 解算有界双臂动作并输出关节控制，读取两个内侧指腹的接触确认抓持。
- `src/world3d/tasks.py` — 定义任务分阶段策略、失败恢复、分段偏好随机动作及物理成功条件。
- `src/world3d/failures.py` — 构造额外的策略性失败阶段，读取物体位移、接触和任务指标确认故障。
- `src/world3d/points.py` — 直接采样几何或反投影融合 RGB-D，裁剪并按体素取样后着色。
- `src/world3d/blender.py` — 保留 Blender 可执行文件解析及持久 EEVEE 工作进程接口。
- `src/world3d/blender_replay.py` — 保留 Blender 重放类名，由统一 RGB 重放器恢复状态并取色。
- `src/world3d/blender_worker.py` — 在 Blender 自带 Python 中构建 EEVEE 场景并输出 RGB。
- `src/world3d/rendering.py` — 为三个 RGB 后端共享可见几何、柔体、相机，并组合 Godot RGB 和 MuJoCo 同帧几何模态。
- `src/world3d/rgb_worker.py` — 统一外部渲染进程的请求提交、响应等待、错误传播及资源回收。
- `src/world3d/godot.py` — 启动常驻 Godot，转换硬边法线、打包布料纹理并拆分相机 RGB 缓冲。
- `src/world3d/godot_worker.gd` — 复用场景和视口，上传布料纹理并读回各相机 RGB。
- `src/world3d/godot_cloth.gdshader` — 以 GPU 纹理更新布料位置、法线与 UV，并绘制织纹和边缘反射。
- `src/world3d/replay.py` — 为重建和导出统一恢复状态、按原曝光渲染并重着色深度点云。
- `scripts/verify_godot.py` — 使用真实六任务五相机检查采集、跨后端重建、数值及视频导出。
- `tests/test_godot.py` — 验证默认值、历史兼容、布料与 RGB 缓冲、进程失败回收及重建/导出契约。
- `Doc/渲染管线.md` — 说明三条入口的后端选择、动态几何、Godot 设置与兼容性。
- `src/reconstruction/__init__.py` — 导出统一帧解析、派生数据及几何光流接口。
- `src/reconstruction/resolver.py` — 按需加载状态/仿真资源，以载荷或一次量化结果补齐同格式回合。
- `src/reconstruction/flow.py` — 按逐几何姿态计算前向光流，精确匹配后复用静态投影并逐帧检查可见性。
- `src/reconstruction/cache.py` — 校验源文件、渲染后端与运行设置及数值精度，跨编码表示复用派生缓存。
- `data/__init__.py` — 导出回合、资产、紧凑数值包、标准化与训练数据接口。
- `data/storage.py` — 适配紧凑采集与延迟物理读取，支持自包含资产、共享资产发布和旧版兼容。
- `data/hdf5_io.py` — 将完整内存 HDF5 镜像单次写为新磁盘文件并拒绝覆盖。
- `data/array_codec.py` — 编解码 RGB、深度、光流与无损数组，并提供包头检查和载荷校验。
- `data/array_archive.py` — 统一紧凑读写、采集期间有界内存编码、延迟视图和载荷复用。
- `data/checks/__init__.py` — 导出输出帧数据契约检查。
- `data/checks/frame_checks.py` — 检查物理数组的维度、精度和有限性。
- `vis/__init__.py` — 导出单回合与数据集批量可视化接口。
- `vis/export.py` — 通过统一解析器按需导出数值/视频，复用同设置载荷并跳过无消费者的显示图。
- `vis/batch.py` — 递归发现回合，有界并行导出并按源顺序记录成功、跳过和失败清单。
- `vis/presentation.py` — 生成深度、标签和光流显示图，管理组合布局及重复曝光图块复用。
- `vis/world3d.py` — 同步显示四指接触力、点云和相机记录，并保留低频观测的最近源帧。
- `scripts/__init__.py` — 声明独立验证与外部示例脚本包。
- `scripts/external_example.py` — 演示外部场景工厂和状态式动作插件。
- `scripts/benchmark.py` — 关闭探索混合，测量固定种子下初始单目标反馈策略成功率。
- `scripts/verify_recording.py` — 逐值核对全模态与元数据重建并测量存储体积。
- `scripts/profile_replay.py` — 基于真实回合分开测量初始化、重建、导出及可选性能剖析。
- `scripts/profile_pipeline.py` — 对单/多回合采集、冷重建和已存读取计时，支持实现快照及数值/载荷对照。
- `tests/test_system.py` — 验证配置、随机化、加速度、接触力、存储及重建契约。
- `tests/test_config_loading.py` — 验证安全 YAML 加载行为及 3DWS 全任务采集预设。
- `tests/test_world3d.py` — 验证初态采样、点云、工作区、指端力及 3D 数值和视频导出。
- `tests/test_clutter_segmentation.py` — 验证杂物物理、同类多实例和两种 Seg 独立采集及重建。
- `tests/test_replay_performance_contract.py` — 验证力图/渲染/缓存契约、无重复帧读取和编码载荷复用。
- `tests/test_visual_export.py` — 验证 RGB/Depth 主视图面积、深度增强及独立视频的原始尺寸和数值契约。
- `tests/test_batch_export.py` — 验证批量源目录映射、逐回合配置与缓存、视频解码和失败隔离。
- `tests/test_optical_flow.py` — 验证光流投影、缓存失效、相机运动、可见性、标签与着色契约。
- `tests/test_scene_coverage.py` — 验证采样/探索/动态目标、无预演反馈及预测工作区隔离。
- `tests/test_array_archive.py` — 验证数值误差、基准/载荷复用校验、物理无损及新旧格式兼容。
- `tests/test_episode_buffering.py` — 验证采集期间编码和回合丢弃、稀疏回填、单次写盘和 HDF5 线程约束。
- `tests/test_unified_episode.py` — 验证在线/离线编码一致、独立资产、稀疏帧号、旧版迁移和相机/精度覆盖。
- `tests/test_target_visibility.py` — 验证目标隐藏贯穿采集/重建/导出/缓存与外部场景，目标仅保留元数据。
- `tests/test_collection_pipeline.py` — 验证联合渲染精度、固定编码、回合重叠及各模态独立采集/重建/导出。
- `tests/test_cuda_physics.py` — 验证 MJWarp 批量状态交换、越界检测和跨任务配额提交。
- `tests/test_pipeline_completion.py` — 验证免解码/一次量化、有界按帧编码及进程回合调度的数值、布局与失败契约。
- `tools/check_index.py` — 检查主项目与 ByteDrive-Robotic 子项目文件索引的完整性、失效项与重复项。
- `Doc/开发规范.md` — 规定项目开发、数据契约、测试和交付要求。
- `Doc/Index.md` — 完整登记全部功能文件与交付文档的职责。
- `Doc/架构与数据契约.md` — 索引系统架构、物理时刻、数据契约与公开接口。
- `Doc/验收记录.md` — 按功能索引实际验证证据、产物位置和已知限制。
- `Doc/重建与导出性能.md` — 索引采集、重建与导出的性能对照和复测方法。
- `requirements-train.txt` — 声明 PyTorch 和 SciPy 训练依赖，并记录可选 CUDA gsplat 后端的版本范围。
- `config/checks/__init__.py` — 导出模型与训练配置静态约束。
- `config/checks/meanflow/__init__.py` — 标识 MeanFlow 专属配置校验包。
- `config/checks/meanflow/model_checks.py` — 校验模型维度、RoPE、分块及训练参数。
- `config/checks/training.py` — 校验 3DWS 共用的预热、EMA、精度及检查点和验证间隔。
- `data/meanflow/__init__.py` — 标识 MeanFlow 专属数据处理包。
- `data/meanflow/learning_preprocessing.py` — 预计算桌面力投影并统一连续量统计与输入预处理。
- `data/meanflow/learning.py` — 冻结episode划分、离线标准化统计、按源频率切重叠窗口及批次补齐。
- `src/model/__init__.py` — 导出世界模型公开接口。
- `src/model/meanflow/__init__.py` — 标识 MeanFlow 模型实现包。
- `src/model/meanflow/layers.py` — 实现SDPA、可微只读条件、只读CLS、低维残差、BlockAttnRes、AdaFuse及共享 SwiGLU。
- `src/model/meanflow/patch_encoder.py` — 在独立Patch内执行分辨率受限卷积、对齐低通下采样及通道编码。
- `src/model/meanflow/world_model.py` — 编码局部输入与条件，支持冻结表征后微调MeanFlow预测头及潜变量rollout。
- `src/model/meanflow/losses.py` — 计算VISReg、自适应加权MeanFlow及稳定性指标，预测头阶段停止骨干梯度并只优化MeanFlow。
- `src/training/__init__.py` — 导出训练、验证、检查点和采样接口。
- `src/training/meanflow/__init__.py` — 标识 MeanFlow 训练实现包。
- `src/training/meanflow/engine.py` — 管理窗口训练、FP32退火、显存选批与累积、预测头冻结、DDP、精确续训及采样。
- `src/training/checkpoints.py` — 维护训练 EMA、各 rank 随机状态、输出锁，以及完整续训点、轻量权重和指标的原子发布。
- `src/training/optimizer.py` — 按标准规则分离权重衰减与免衰减（偏置、Norm、查询嵌入等）AdamW 参数组。
- `src/training/compile.py` — 检测 Triton/CUDA 编译可用性并提供保持权重键名的模型方法编译封装。
- `src/training/checks/__init__.py` — 校验训练设备的 CUDA BF16 支持。
- `src/training/distributed.py` — 管理训练进程组、原生 DDP 包装、分片统计及 3DWS 持久通信桶和异步梯度归约。
- `src/training/schedule.py` — 按计划优化器步数构建线性预热与带可选下限的余弦退火调度。
- `scripts/meanflow/verify_world_model.py` — 使用显式真实短片段分别检查默认模型与训练联通。
- `scripts/meanflow/__init__.py` — 标识 MeanFlow 验证脚本包。
- `scripts/verify_world_model.py` — 保留 MeanFlow 真实片段验证的外部入口。
- `tests/meanflow/test_world_model.py` — 验证因果性、掩码、CLS隔离、寄存器、官方时间尺度与自适应MeanFlow梯度。
- `tests/meanflow/test_learning_pipeline.py` — 验证投影守恒、统计隔离、窗口边界/尾块丢弃、裁剪监控、续训和采样。
- `tests/meanflow/test_ddp_learning.py` — 使用FileStore检查CPU双进程DDP、JVP、空验证分片及跨冻结阶段累积/续训。
- `tests/meanflow/test_training_phases.py` — 验证退火边界、CUDA模拟显存选批、有效批量、冻结参数及跨阶段精确续训。
- `Doc/模型与训练.md` — 索引模型结构、损失、标准化、训练接口与验证边界。

## 3DWS 点云自编码器

- `config/checks/world3d_encoder_decoder.py` — 校验点云自编码器的网格、3DGS 渲染头、潜空间去噪、相机采样、对数深度阈值、损失权重与训练设置。
- `data/world3d/__init__.py` — 导出 3DWS 回合划分、抽帧、点云帧读取与多视角渲染帧读取接口。
- `data/world3d/point_clouds.py` — 统一划分与按步长抽帧点云和多视角回合，按训练索引读取各路原图与分辨率分组的渲染监督。
- `data/world3d/view_index.py` — 校验 3DWS 多视角归档的标定及编码包头，并维护逐归档索引。
- `src/model/world3d/__init__.py` — 标识 3DWS 模型包。
- `src/model/world3d/encoder_decoder/__init__.py` — 导出点云自编码器、3DGS 渲染器及稀疏解码结果。
- `src/model/world3d/encoder_decoder/checks/__init__.py` — 校验点云、latent、编解码工作区输入及 Triton CUDA 运行能力。
- `src/model/world3d/encoder_decoder/gaussian_features_cuda.py` — 聚集并打包一阶球谐可见 3DGS 属性的 Triton CUDA 算子。
- `src/model/world3d/encoder_decoder/gaussian_covariance_cuda.py` — 融合已正交化旋转、轴尺度和工作区伸缩，计算打包协方差及其梯度。
- `src/model/world3d/encoder_decoder/sparse.py` — 实现双序 3D 莫顿序列化、10 维无特征分解局部几何特征、序列化局部注意力块、可复用稀疏规则表及体素池化和降采样。
- `src/model/world3d/encoder_decoder/sparse_cuda.py` — 复用稀疏和稠密体素深度卷积的 Triton 前向与反向核。
- `src/model/world3d/encoder_decoder/point_qk_cuda.py` — 融合逐头 Q/K 归一化与部分 3D 旋转位置编码的 Triton CUDA 算子。
- `src/model/world3d/encoder_decoder/model.py` — 打包编码变长点云并生成逐体素 RMSNorm latent，经四级占用解码选择最细体素并生成稀疏 3DGS（含 PackedGaussianGrid）。
- `src/model/world3d/encoder_decoder/renderer.py` — 投影选中的 GS，以 CPU 屏幕分块或设备索引打包渲染各路原尺寸 RGB、期望深度与语义概率。
- `src/model/world3d/encoder_decoder/losses.py` — 跨原尺寸相机归约逐类重建与渲染指标，并提供覆盖、不透明度软边界监督和解码前潜空间扰动。
- `src/model/world3d/encoder_decoder/ssim_cuda.py` — 融合计算五项 SSIM 窗口矩的 Triton CUDA 算子。
- `src/training/episode_sampling.py` — 提供 3DWS 与 Robotic 共用的回合分块混洗、全局置换与可续训帧采样器。
- `src/training/validation_prefetch.py` — 在训练首批到达后预启动首轮持久验证加载器。
- `src/training/world3d/__init__.py` — 标识 3DWS 训练组件包。
- `src/training/world3d/encoder_decoder/__init__.py` — 导出点云自编码器训练、设备选择和检查点加载接口。
- `src/training/world3d/encoder_decoder/cloud_batches.py` — 复用共享采样器管理点云相机选择索引，并按分辨率预取打包监督张量。
- `src/training/world3d/encoder_decoder/engine.py` — 管理真值到预测的网格过渡、相机监督、分视图反传、分布式归约、精度策略及游标恢复。
- `tests/world3d/test_encoder_decoder.py` — 验证稀疏 GS、网格过渡、深度覆盖与双侧覆盖梯度、分视图反传、精度策略及 v14 精确续训。

## 3DWS 动作条件预测器

- `config/checks/world3d_world_model.py` — 定义阶段预测步数，校验预测器架构、帧差权重、流式训练及退火设置。
- `data/world3d/latent_windows.py` — 对齐命令和点云帧、发布逐回合 v4 缓存并构造连续窗口和批次。
- `data/world3d/latent_pack.py` — 原子构建共享连续 latent 缓存，提供映射、常驻或页锁定组批。
- `src/model/world3d/world_model/__init__.py` — 导出双臂动作条件预测器。
- `src/model/world3d/world_model/checks/__init__.py` — 校验历史 latent 和双臂条件的输入形状。
- `src/model/world3d/world_model/model.py` — 实现全时空因果注意力、分轴 4D RoPE、Fourier 动作编码、两级记忆、RMSNorm 预测头及多卡训练的按块编译。
- `src/training/precision.py` — 共享 FP32 算术作用域及保持有效批量的显存选批逻辑。
- `src/training/world3d/world_model/__init__.py` — 导出离线编码、训练和推理加载接口。
- `src/training/world3d/world_model/engine.py` — 管理离线编码、缓存、四阶段训练及满组异步梯度归约、余弦下限、尾部 EMA、流式续训和长程评估。
- `src/training/world3d/world_model/latent_residency.py` — 估算可用内存并选择 CUDA、RAM 或内存映射驻留层级。
- `src/training/world3d/world_model/rollout.py` — 实现教师强制、自回归、AR(1) 噪声与流形重归一化、帧差加权半 MSE、分段反传、FP32 尾部判断及显存探测。
- `src/training/world3d/world_model/stream.py` — 将连续轨迹切块，调度活跃流、微批和跨更新的模型状态及上一真实 latent。
- `tests/world3d/test_world_model.py` — 验证预测器结构、分块编译与 TBPTT 梯度、FlexAttention 分派、v4 缓存、开环选优及 FP32 尾部续训。
- `tests/world3d/test_training_io.py` — 验证连续缓存发布、读值、容量回退和点云多进程预取。
- `tests/world3d/test_training_ddp.py` — 验证双进程异步归约、空 rank 和失败收尾、相机子集续训、rank 0 诊断、EMA、检查点轮换及阶段 2 开环汇总。

## README 主题文档

- `Doc/overview.md` — 英文指南，介绍两条项目管线并链接演示与项目许可。
- `Doc/overview.zh-CN.md` — 简体中文指南，介绍两条项目管线并链接演示与项目许可。
- `Doc/data/world3d.md` — 英文指南，说明双臂任务、相机和点云配置、策略配额与叠布预设。
- `Doc/data/world3d.zh-CN.md` — 简体中文指南，说明双臂任务、相机和点云配置、策略配额与叠布预设。
- `Doc/data/push-t.md` — 英文指南，说明独立 Push T 的采集、目标切换、场景随机化与模态设置。
- `Doc/data/push-t.zh-CN.md` — 简体中文指南，说明独立 Push T 的采集、目标切换、场景随机化与模态设置。
- `Doc/data/archives.md` — 英文指南，说明回合格式、写入模式、压缩精度与数值读取。
- `Doc/data/archives.zh-CN.md` — 简体中文指南，说明回合格式、写入模式、压缩精度与数值读取。
- `Doc/models/push-t-meanflow.md` — 英文指南，说明 MeanFlow 的数据要求、训练窗口、训练与验证入口。
- `Doc/models/push-t-meanflow.zh-CN.md` — 简体中文指南，说明 MeanFlow 的数据要求、训练窗口、训练与验证入口。
- `Doc/models/3dws-autoencoder.md` — 英文指南，说明 3DWS 自编码器的点云输入、latent 接口与训练入口。
- `Doc/models/3dws-autoencoder.zh-CN.md` — 简体中文指南，说明 3DWS 自编码器的点云输入、latent 接口与训练入口。
- `Doc/models/3dws-predictor.md` — 英文指南，说明 3DWS 预测器的逐帧数据要求、记忆接口与四阶段训练入口。
- `Doc/models/3dws-predictor.zh-CN.md` — 简体中文指南，说明 3DWS 预测器的逐帧数据要求、记忆接口与四阶段训练入口。
- `Doc/models/robotic-vision.md` — 英文指南，说明 ByteDrive-Robotic 三视角标定 3D 视觉模型的输入输出、运行命令与可选加速开关。
- `Doc/models/robotic-vision.zh-CN.md` — 简体中文指南，说明 ByteDrive-Robotic 三视角标定 3D 视觉模型的输入输出、运行命令与可选加速开关。
- `Doc/usage/setup.md` — 英文指南，说明项目环境、可选训练依赖与验证命令。
- `Doc/usage/setup.zh-CN.md` — 简体中文指南，说明项目环境、可选训练依赖与验证命令。
- `Doc/usage/reconstruction.md` — 英文指南，说明回合检查、模态补齐、派生缓存与复用。
- `Doc/usage/reconstruction.zh-CN.md` — 简体中文指南，说明回合检查、模态补齐、派生缓存与复用。
- `Doc/usage/export.md` — 英文指南，说明数值包、组合和独立视频及批量导出。
- `Doc/usage/export.zh-CN.md` — 简体中文指南，说明数值包、组合和独立视频及批量导出。
- `Doc/usage/rendering.md` — 英文指南，说明 Godot、OpenGL 与 Blender 的采集和离线重渲染配置。
- `Doc/usage/rendering.zh-CN.md` — 简体中文指南，说明 Godot、OpenGL 与 Blender 的采集和离线重渲染配置。
- `Doc/usage/python-integration.md` — 英文指南，说明外部场景、控制器和记录会话接口。
- `Doc/usage/python-integration.zh-CN.md` — 简体中文指南，说明外部场景、控制器和记录会话接口。

## 架构与数据契约技术文档

- `Doc/architecture/pipeline.md` — 说明两条采集管线、配置职责、物理快照与时间语义。
- `Doc/architecture/push-t-coverage.md` — 定义 Push T 的场景采样、目标事件、控制策略与时序记录。
- `Doc/architecture/world3d-collection.md` — 定义双臂任务、工作区、策略组、终止状态、抓持与初态随机化。
- `Doc/architecture/world3d-modalities.md` — 说明 3DWS 相机标定、点云采样和双臂及指端字段契约。
- `Doc/architecture/world3d-latents.md` — 定义预测时序、动作差分、窗口索引和 v4 latent 缓存身份。
- `Doc/architecture/episode-format.md` — 定义回合 HDF5 版本、字段布局、写入流程、并发与历史兼容。
- `Doc/architecture/push-t-sensors.md` — 定义独立 Push T 的相机模态、标签、深度、力场与输出单位。
- `Doc/architecture/python-api.md` — 列出项目公共 Python 接口、导出配置优先级和派生缓存契约。
- `Doc/architecture/export-format.md` — 定义紧凑编码、基准、光流、视频与导出清单格式。

## 模型参考技术文档

- `Doc/models/meanflow-architecture.md` — 说明 MeanFlow v3 的骨干、局部编码、遮蔽、采样和训练损失。
- `Doc/models/meanflow-training.md` — 说明训练窗口、离线标准化、精度退火、检查点与验证命令。
- `Doc/models/3dws-autoencoder-reference.md` — 记录 v17 自编码器的 latent、稀疏 GS 解码、网格过渡、训练目标 v14 与评估契约。
- `Doc/models/3dws-predictor-reference.md` — 记录预测器的全时空注意力、架构配置、两级记忆、帧差加权和流式训练契约。
- `Doc/models/robotic-vision-reference.md` — 记录 ByteDrive-Robotic 三视角 3D 视觉模型的数据契约、模型结构、加速后端、检查点与指标口径。

## 性能报告技术文档

- `Doc/performance/push-t.md` — 记录 Push T 采集、进程并行、冷重建及数值写入的历史对照。
- `Doc/performance/replay.md` — 记录 Push T 冷重建、缓存命中、预览视频的历史计时与复测入口。
- `Doc/performance/world3d.md` — 记录多视角 3DWS 采集、跨管线剖析及 3DWS 与 Robotic 的 CUDA 训练对照。

## 验收记录技术文档

- `Doc/validation/rendering.md` — 保存 Godot 后端、帧传输与 MuJoCo 跨版本重放的验收证据。
- `Doc/validation/world3d-collection.md` — 保存双臂场景、点云、指腹力、故障恢复和探索轨迹验收记录。
- `Doc/validation/meanflow.md` — 保存 MeanFlow 版本、窗口变更、精度退火和 CPU/DDP 训练验收记录。
- `Doc/validation/push-t-pipeline.md` — 保存 Push T 场景、控制、物理记录、重建及归档的历史验收证据。
- `Doc/validation/push-t-export.md` — 保存 Push T 光流、标签色表、批量目录导出和视频布局验收记录。
- `Doc/validation/collection-performance.md` — 保存 Push T 和 3DWS 采集热点、候选对照与最终改动验收。
- `Doc/validation/3dws-autoencoder.md` — 保存自编码器各版本的 CPU 回归和结构计算量对照。
- `Doc/validation/3dws-predictor.md` — 保存预测器宽度、时空注意力、两级记忆和分阶段训练的验收证据。
- `Doc/validation/robotic-vision.md` — 保存 ByteDrive-Robotic 视觉模型的历史验收边界与本轮定向验证记录。

## ByteDrive-Robotic 三视角 3D 视觉子项目

- `ByteDrive-Robotic/.gitattributes` — 统一子项目文本文件的 LF 换行。
- `ByteDrive-Robotic/.gitignore` — 排除子项目虚拟环境、缓存、模型权重和运行输出。
- `ByteDrive-Robotic/README.md` — 提供 ByteDrive-Robotic 英文运行说明与主项目文档链接。
- `ByteDrive-Robotic/README.zh-CN.md` — 提供 ByteDrive-Robotic 简体中文运行说明与主项目文档链接。
- `ByteDrive-Robotic/requirements.txt` — 声明子项目 CPU 数据与模型所需依赖。
- `ByteDrive-Robotic/requirements-cuda.txt` — 声明子项目正式 CUDA 训练与验证所需依赖。
- `ByteDrive-Robotic/config/__init__.py` — 合并子项目默认配置与覆盖并解析数据、权重和输出路径。
- `ByteDrive-Robotic/config/default.yaml` — 声明子项目数据、模型、训练、监督和可选后端默认值。
- `ByteDrive-Robotic/config/robotic-train-4h.yaml` — 启用经 L4 短训对照选出的 Robotic CUDA 训练配置。
- `ByteDrive-Robotic/config/schema.py` — 校验子项目配置字段类型、范围及固定 GS 布局。
- `ByteDrive-Robotic/robotic_vision/__init__.py` — 显式注册子项目配置包。
- `ByteDrive-Robotic/robotic_vision/__main__.py` — 提供数据检查、训练和验证命令行入口。
- `ByteDrive-Robotic/robotic_vision/archives.py` — 索引主项目原始回合并读取同帧编码与渲染监督数据。
- `ByteDrive-Robotic/robotic_vision/attention.py` — 执行相机标定投影、按原生特征组采样并联合各视角的可变形注意力与后端分发。
- `ByteDrive-Robotic/robotic_vision/attention_cuda.py` — 融合标定注意力采样值加权聚合的 Triton CUDA 算子。
- `ByteDrive-Robotic/robotic_vision/attention_sampling_cuda.py` — 融合双线性采样与注意力加权归约的 Triton CUDA 算子。
- `ByteDrive-Robotic/robotic_vision/batches.py` — 复用主项目采样器并兼容旧检查点顺序，按原始分辨率组批、管理持久 worker 与预取。
- `ByteDrive-Robotic/robotic_vision/checks/__init__.py` — 校验视觉模型张量接口及 CUDA/gsplat 运行环境。
- `ByteDrive-Robotic/robotic_vision/collector.py` — 在私有命名空间中加载显式指定的主项目源码树。
- `ByteDrive-Robotic/robotic_vision/feature_cache.py` — 按 RGB 内容、权重与计算精度缓存冻结 DINO 特征并支持按需编码。
- `ByteDrive-Robotic/robotic_vision/model.py` — 实现 16 px 原生 DINO 特征提取、体素 Encoder/Decoder、Occ 与稀疏 3DGS。
- `ByteDrive-Robotic/robotic_vision/rendering.py` — 复用主项目批量渲染器与 3DWS 重建损失。
- `ByteDrive-Robotic/robotic_vision/training.py` — 运行视觉重建训练、验证、EMA、验证预取及步级续训。
- `ByteDrive-Robotic/tests/test_vision.py` — 覆盖导入隔离、配置、模型、归档、缓存、CPU 回退及续训契约。
