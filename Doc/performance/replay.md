# Push T 重建、预览与复测

[重建与导出性能索引](../重建与导出性能.md)

各条记录沿用对应版本的配置、样本和验证环境。`output/` 路径指历史运行的本地产物。

## 2026-11-09：历史重建与预览导出优化

本文计时对应性能优化阶段的原组合视频布局。后续已调整主视图面积、Depth 灰阶和视频编码选项，并新增多条独立视频导出，工作量不同；下方耗时不直接作为新模式的速度承诺。相关可视化验收见 [验收记录](../validation/push-t-export.md)。

验证日期：2026-11-09。使用本机真实数据 `output/datasets/episode_000042_20261109T095222412878Z.h5`，301 帧、10 Hz、仅元数据，包含小球与方块杂物；分辨率和压缩参数保持记录中的原值。

## CUDA 与实际执行路径

在 MuJoCo 4.0.0 离屏上下文直接读取的 OpenGL 信息：

- Vendor: Intel
- Renderer: Intel(R) Arc(TM) Graphics
- Version: 4.6.0 - Build 32.0.101.8860

当前程序使用经典 OpenGL 渲染，已经使用 Intel 图形设备。NumPy 力图在 CPU 计算，FFmpeg libx264 在 CPU 编码；当前没有 CUDA 调用。缺少 CUDA 不能解释为没有 GPU 渲染，安装 CUDA 也不会自动加速现有 NumPy、PNG、gzip 或 libx264 代码。[MuJoCo 官方渲染说明](https://mujoco.readthedocs.io/en/latest/programming/rendering.html)

## 定位结果

优化前，前 40 帧的直接分段计时为：总解析约 3.629 s，其中力估计约 2.155 s（59%），相机渲染/读回约 1.260 s（35%）。这组分段是独立计时，未将嵌套 cProfile 累积时间重复相加。

主要问题是：每个接触对对整张 256×256 桌面计算距离；逐帧重载 MJB/分配 MjData；重复扫描模型补丁前缀；重复读取帧和模态索引；实例/语义伪色反复逐标签全图扫描；export 没有读取已有的派生重建文件。

仅元数据没有图像和稠密力，首次补齐确实需要重新计算。完整 export 还要逐帧展开无损 NPY、PNG，文件数量和 PNG 编码另有成本，下面的导出对比明确使用 preview-only。

## 保持数据契约的优化

- 解析几何体用保守投影包围盒裁剪距离采样；仍使用原全图归一化/累加顺序。
- 基线模型数组只保存一次，复用模型和 MjData；随机访问和惯性属性回退有回归测试。
- 缓存 HDF5 数据集句柄/模态索引；模型补丁增量解析，支持倒序查询。
- export 和派生写入直接使用 resolver 已读的 last_frame；伪色改为颜色表查询。
- 自动复用同源、同参数、已完成的派生文件；自定义位置支持 export --derived。重复重建相同目标直接返回，失效缓存不会覆盖原数据。

原始 HDF5、数组字段/dtype/分辨率、力估计模型和随机化均未改变。派生文件增加来源身份属性，Python 来源标记增加 cached。未添加依赖，也未修改用户已有的 10 Hz 配置。

## 实测比较

冻结同一份数据，独立进程分别加载优化前源码快照与当前实现，交替执行 3 轮，排除 cProfile，取中位数。初始化单独计时约 0.01 s。

| 前 40 帧工作量 | 优化前 | 优化后 | 加速 |
| --- | ---: | ---: | ---: |
| 缺失模态解析 | 3.630 s | 2.109 s | 1.72× |
| 重建并压缩写入派生 HDF5 | 5.422 s | 3.235 s | 1.68× |
| 综合预览视频导出 | 5.795 s | 3.384 s | 1.71× |

此外，对 301 帧逐个交替比较原/新力估计，1,505 张力图和诊断全部逐值相同；两版力估计总计时约 15.311 s / 5.111 s，约 3×。全流程前 40 帧的 400 张模态数组及 3 张综合 PNG 也逐值相同。

完整 301 帧首次重建并写入缓存约 23.995 s，派生文件 59,056,462 bytes；之后 3,010 张数组全部命中缓存，读取约 5.151 s，预览导出约 13.833 s，未创建相机渲染上下文。该完整回合计时是单次测量，与上表三轮中位数区分。原始回合未改写。

最终 28 项测试通过，包含四类旋转解析形状裁剪前后的一致性、惯性属性反向跳帧、缓存命中时禁止重新渲染/估计、部分缓存补全、源文件/参数失效、自定义缓存路径和原回合/派生输入区分。301 帧新 MP4 已全部解码检查，原始回合与冻结副本的 SHA256 一致；compileall、文件索引和空白检查通过。

测量文件位于 `output/performance/`：baseline-resolve.prof/txt、baseline-export.prof/txt、alternating-summary.json、consistency.json、full-cache.json。改进后的用户预览位于 `output/exports/seed42-preview-fast/`，保留原预览目录。

## 使用与复测

```powershell
# 原回合路径；不要选择 *.derived-*.h5
.\.venv\Scripts\python.exe -m src.cli reconstruct output/datasets/episode_000042_20261109T095222412878Z.h5
.\.venv\Scripts\python.exe -m src.cli export output/datasets/episode_000042_20261109T095222412878Z.h5 --preview-only --output output/exports/another-preview

# 自定义缓存位置
.\.venv\Scripts\python.exe -m src.cli export '原回合.h5' --derived '自定义派生.h5' --preview-only

# 独立测量；输出目录要求尚不存在，--profile 另行保存剖析
.\.venv\Scripts\python.exe -m scripts.profile_replay '原回合.h5' --frames 40 --output output/performance/new-run --profile
```

源文件同目录有有效缓存时，复测脚本会测量缓存路径；冷重建应使用不含派生文件的独立源数据副本，旧 schema 1 数据还需复制其外部 `assets/`。新回合内嵌资产。不要把缓存命中的时间当作首次渲染速度。跨设备、硬件视频编码器和 CUDA 实现未进行对比。
