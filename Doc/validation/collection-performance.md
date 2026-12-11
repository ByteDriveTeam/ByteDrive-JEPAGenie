# 采集性能审计验收

[验收记录索引](../验收记录.md)

各条记录沿用对应版本的配置、样本和验证环境。`output/` 路径指历史运行的本地产物。

## 2026-11-29 采集管线增量性能审计

按[开发规范](../开发规范.md)审查当前 PushT 与双臂采集调用链，在已有未提交优化的工作树上建立独立源码快照。保留全部已有修改；本轮最终新增修改为[配置入口](../../config/__init__.py)、[配置加载测试](../../tests/test_config_loading.py)、[文件索引](../Index.md)、[性能报告](../performance/world3d.md#2026-11-29-增量采集审计)和本验收记录。没有新增依赖、配置项或外部数据格式变化。

最终配置入口优先使用可用的 LibYAML 安全加载器，缺失时仍用 Python SafeLoader，保留逐次读盘、独立对象和原校验。6 轮交替、每轮 20 次完整配置加载，中位数 21.884→3.717 ms，耗时下降约 83.0%。仅切换加载器的实际 PushT 91 帧对照，3 轮中位数 3.593→3.514 s；整体差较小，未据此承诺稳定的总吞吐提升。

点云精确像素缓存的固定记录测量只有约 2.2% 局部收益，增加约 30.3 MiB 内存，三组完整 OpenGL 回合计时未改善，已撤回；点云源码恢复为开始时版本。候选实验和最终实现的结论在报告及 comparison.json 中分开。

最终保留版本在项目虚拟环境中执行：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_config_loading.py tests/test_world3d.py tests/test_system.py tests/test_collection_pipeline.py tests/test_episode_buffering.py tests/test_array_archive.py tests/test_unified_episode.py tests/test_pipeline_completion.py tests/test_optical_flow.py -q --basetemp output/validation/collection-opt-20261129/pytest-final-retained
```

151 项通过，耗时 41.57 s。覆盖安全加载器的默认值/覆盖语义、YAML off 兼容、文件更新、配置对象隔离和不安全 Python 标签拒绝；同时执行采集、隔离快照、接触力、RGB-D/光流、点云、回合缓冲、编码、旧版兼容、重建和有界调度回归。语法检查、100 文件索引和 git diff --check 通过。编译检查在受限环境写入既有 __pycache__ 失败后，用同一项目解释器在限制外重试通过；没有修复或改动环境。

本机真实 MuJoCo/OpenGL 与 Blender Vulkan 的短回合验证共逐帧对照 961 帧，其中最终 YAML 控制实验 273 帧的全部帧载荷和资产内容一致。Blender 候选对照的两张 RGB 共 10 个通道有差异，最大 8/255，单列为渲染差异；物理状态、动作、接触力及点云坐标一致。原始档案、开始时源码快照、剖析、计时和核对脚本保留在 collection-opt-20261129（`output/validation/collection-opt-20261129/`）。未进行 4 小时持续采集或长期吞吐验收。

---
