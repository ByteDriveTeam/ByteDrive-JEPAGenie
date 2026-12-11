# External Python integration

[Documentation index](../../README.md) · [简体中文](python-integration.zh-CN.md)

A scene factory returns `src.scene.SceneSpec`. A controller factory returns an object with `choose(model, data, task)`. Configure a factory as `module:factory`. A standalone Python program can also use `src.recording.RecordSession` to submit frames directly.

```powershell
.\.venv\Scripts\python.exe -m scripts.external_example
```

The example includes an external scene factory and a stateful controller. A custom task declares its action and termination metrics via `task.action_adapter` and `task.metrics_adapter`. Tasks other than Push T need a custom controller. Dense force estimation for custom meshes needs a distance-sampling plugin. Visual reconstruction uses the archived MJB and can run independently of the original scene factory.

[External example source](../../scripts/external_example.py) · [Public Python APIs (Chinese)](../architecture/python-api.md#公共-python-接口) · [Read archived arrays directly](../data/archives.md)
