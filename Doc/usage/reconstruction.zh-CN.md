# 检查与重建回合

[文档索引](../../README.zh-CN.md) · [English](reconstruction.md)

## 检查与重建 Push T

重建异版本的 Push T 回合时使用内嵌场景重编译模型，并在恢复物理状态前校验状态布局。以下命令从默认采集目录选择最近的顶层原始回合。

```powershell
$episode = (Get-ChildItem output\datasets\*.h5 | Where-Object Name -notlike '*.derived-*' | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
.\.venv\Scripts\python.exe -m src.cli inspect $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_semantic
.\.venv\Scripts\python.exe -m src.cli reconstruct $episode --modalities seg_instance
```

重建直接恢复各输出帧，不通过动作重跑轨迹。图像和力图已存在时直接使用；缺失时才计算。加速度和原始接触力直接读取记录，不从 `F=ma` 反推。精确一致性验证针对相同 MuJoCo 版本及本机渲染后端，不承诺跨 GPU/驱动的像素逐位一致，也不恢复未采样的帧间过程。

`seg` 同时选择语义和实例分割，保存的语义图沿用 `seg_class` 数组路径。关闭所有可选模态时，仍保留必存物理记录。

[必存字段](../data/archives.zh-CN.md)

## 检查与重建 3DWS

```powershell
$world3dEpisode = 'path/to/3dws-episode.h5'  # 改为原始回合路径
.\.venv\Scripts\python.exe -B -m src.cli inspect $world3dEpisode
.\.venv\Scripts\python.exe -B -m src.cli reconstruct $world3dEpisode --modalities robot,point_cloud
```

`robot` 选择已记录的动作、状态与接触力。原档包含点云时可加 `point_cloud`。RGB 默认复用原档。显式更换后端和跨 MuJoCo 版本的条件见渲染说明。

[3DWS 渲染后端](rendering.zh-CN.md)

## 派生回合与缓存复用

`reconstruct` 默认生成原回合同目录下的 `原文件名.derived-参数哈希.h5`，之后 `export 原回合 --preview-only` 会自动复用其中匹配的帧和模态。重复同参数重建会直接返回已完成结果。只重建部分帧时，其余帧仍需计算。改变原文件、相机或力参数会使对应缓存失效。

若重建时指定了自定义输出位置，使用 `export 原回合 --derived 自定义派生文件.h5 --preview-only` 显式复用。新的统一格式补齐结果也可直接作为回合输入，旧版只含模态的派生缓存仍不能作为原始场景输入。export 和 reconstruct 保持源文件只读，不自动向源回合写入模态。抽帧结果保留源帧号及累计模型补丁，两种读取器均支持；若未保存相邻源帧且缺少对应光流，不会把跳帧位移冒充相邻帧光流。

当前经典渲染器使用 OpenGL，不要求 CUDA；力场估计为 NumPy CPU 计算，视频编码使用 CPU libx264。仅需要预览时应使用 `--preview-only`；默认完整导出额外写紧凑数值包，NPY 兼容模式才展开 NPY 和 PNG。实测瓶颈与前后对比见 [重建与导出性能](../performance/replay.md)。

[导出数值与视频](export.zh-CN.md)
