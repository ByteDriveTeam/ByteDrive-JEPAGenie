# HDF5 归档与数值编码

[文档索引](../../README.zh-CN.md) · [English](archives.md)

## 回合格式与读取器

在线采集、仅元数据后补齐、reconstruct 和紧凑 export 共用同一个 ArrayArchiveWriter：

| 内容 | 所有新回合文件共同契约 |
| --- | --- |
| 格式 | schema_version=2、array_archive_version=3；每源帧的 arrays / physics / metadata，共享 baselines |
| RGB / 深度 / 光流 | 相同 6-bit RGB、基准深度残差和量化稀疏光流编码 |
| 标签、力图、物理记录 | 同样无损，保持原 dtype / shape / 单位 |
| 场景资产 | 同样内嵌完整模型资产，支持独立精确状态恢复和重渲染 |
| 读取 | EpisodeReader / FrameResolver 用于场景，ArrayArchiveReader 用于直接数值读取，两类接口都可打开在线与离线结果 |

仅元数据采集使用相同结构，只是暂时没有模态数组；补齐后仍是相同格式。相同场景状态和精度下，在线/离线模态解码值与编码载荷一致；文件整体字节数可以因来源、配置中的采样开关、时间统计和缓存身份属性不同而不同。已保存模态优先复用，重复导出相同精度不会叠加量化误差。旧版无损回合、旧独立数值包 1/2 和旧派生缓存保留只读兼容；不改写旧文件，导出或 reconstruct 可另存统一格式。

即使关闭全部模态，也保留每个输出帧的完整 integration state、`qacc`、`qacc_warmstart`、实体运动、原始接触位置/力/力矩及模型属性变更。物理与输出频率以当前配置为准，只保存输出帧。

稠密力图为**穿透权重与求解器合力约束的估计**：每格保存法向和两路切向力，单位 N，接触区域有稠密分布；局部值不是独立弹性传感单元的物理解。详细定义见 [架构与数据契约](../architecture/push-t-sensors.md#稠密力场契约)。

[HDF5 详细布局](../architecture/episode-format.md#回合头与字段布局)

## 写入方式与内存

Push T 默认使用 `storage.write_mode: episode`。采集时把原始数组和事件复制到内存，回合收尾时批量编码并构建完整的内存 HDF5 镜像，再通过一次应用层写入生成 partial 文件，关闭后原子发布。操作系统可能把这次写入拆成多个磁盘请求。共享的场景资产 ZIP 在初始化时单独保存一次。紧凑导出 `arrays.h5` 同样先累积所选帧，匹配的已有载荷直接复用，其余数组在收尾时编码并统一写盘。

`storage.encoding_workers: 4` 控制 episode 收尾的并行数组编码，设为 1 可串行执行；每个回合的 HDF5 由其唯一写入线程按顺序操作。`storage.overlap_episodes: true` 在多回合 episode 采集中将上一回合编码/写盘与下一回合物理/渲染重叠，最多一个后台回合；所有 OpenGL 操作留在主线程，collect 返回前等待全部文件发布，后台异常会传回调用方。单回合及 stream 保持同步，设为 false 可关闭重叠。相机 Depth/Seg 共享一次绘制和读回，全模态每帧由三次绘制减为两次；光流继续复用未量化几何与精确匹配的静态投影，遮挡仍逐帧检查。采集、重建与导出共用这些实现。性能测量及复测方法见 [重建与导出性能](../performance/push-t.md)。

内存按未压缩数组而非最终文件大小计算：例如单相机 512×512、20 秒/30 Hz 全模态含光流约需 4.4 GiB 纯模态缓冲，另加物理/事件和压缩 HDF5 镜像等临时内存；当前相机默认 256×256。启用跨回合重叠时，最多保留两个回合的原始缓冲，不累积整个数据集；内存紧张时可关闭 overlap_episodes。`write_mode: stream` 可恢复逐帧追加方式，使用同一紧凑格式；`flush_every` 仅该模式生效。可捕获异常会尝试将已累积完整帧写为未完成 partial；进程被强制结束或断电时，内存模式没有当前回合的磁盘恢复前缀。

编码线程按帧合并数组任务，最多预取 `2×storage.encoding_workers` 帧，HDF5 仍由唯一写入线程操作。`storage.episode_workers` 与 `export.episode_workers` 控制独立回合进程数，默认 1；目录导出和 collect 可用 `--workers 2` 开启双进程，不生成额外缓存或副本。采集多进程替代原跨回合重叠，每个进程拥有一个回合缓冲及自己的模型、GL 和 HDF5。Windows 外部 Python 程序启用多进程时应在 `if __name__ == '__main__':` 中调用；CLI 已处理入口保护。示例：

3DWS 采集要求 `storage.write_mode: episode`，在采集期间编码数组。采集字段与配额见双臂数据说明。

[3DWS 双臂采集](world3d.zh-CN.md)

## 数值编码与精度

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

所有新回合统一使用 schema_version=2 / array_archive_version=3，与位宽和生成来源无关。每个 RGB 编码包自身保存位宽和还原公式，因此旧文件不会被新默认值重新解释。完整关闭后从 partial 原子发布，已有包拒绝覆盖。manifest.numeric_export 保存实际设置、路径、原始数组字节数、完整文件大小及倍率；新包大小还包括内嵌模型资产。倍率参考原始数值数组，不包含视频/PNG；它随场景复杂度、运动比例和帧数变化。

[数值导出命令](../usage/export.zh-CN.md) · [紧凑数值导出契约](../architecture/export-format.md#紧凑数值导出契约)

## 读取数值归档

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

## Push T 光流

光流由原始相邻记录帧的深度、逐几何姿态和逐相机标定做刚性表面投影计算，包含平移、旋转和相机运动；不使用 RGB 运动估计。解码数值为 float32 H×W×2，通道是向右 du、向下 dv，单位为像素/原始记录帧间隔；抽帧 `0,30,60` 时仍计算 `0→1、30→31、60→61`。flow_valid 表示几何位移可计算；遮挡/出画的点仍可有位移，flow_visible 单独标明下一帧是否可见（几何 ID 和深度一致性的栅格近似）。末帧没有下一帧，位移为 NaN、两个掩码均为 False，不伪装成零运动。几何尺寸改变或不受支持的非刚性表面也不产生有效对应。帧配对与实际 `dt_s` 写入清单和逐帧元数据。NPY 模式沿用对应的 flow.npy / flow_valid.npy / flow_visible.npy 文件。
