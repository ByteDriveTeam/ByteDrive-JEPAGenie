# 外部 Python 程序接入

[文档索引](../../README.zh-CN.md) · [English](python-integration.md)

场景工厂返回 `src.scene.SceneSpec`，控制器工厂返回具有 `choose(model, data, task)` 的对象。通过 `module:factory` 配置接入；独立程序也可调用 `src.recording.RecordSession` 逐帧提交数据。

```powershell
.\.venv\Scripts\python.exe -m scripts.external_example
```

示例包含外部场景工厂和状态式控制器。自定义任务通过 `task.action_adapter`、`task.metrics_adapter` 声明动作和终止指标；非 Push T 任务需要自己的控制器。自定义网格的稠密力估计需要距离采样插件，视觉重建使用已保存的 MJB，不依赖原场景工厂。

[外部接入示例源码](../../scripts/external_example.py) · [公开 Python 接口](../architecture/python-api.md#公共-python-接口) · [直接读取归档数组](../data/archives.zh-CN.md)
